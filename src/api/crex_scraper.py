"""
CREX Cricket Scraper.

Scrapes T20 match schedules, venues, and squad data from crex.com.
Replaces the ESPN Cricinfo scraper with a more reliable HTML-based approach.

Key pages:
- Schedule: https://crex.com/schedule — fixtures load via ``POST https://crickapi.com/fixture/getFixture`` (SSR may still embed legacy ``script#app-root-state`` data)
- Match Info (legacy): https://crex.com/scoreboard/{match_id}/{series_id}/{match_type}/{team1_id}/{team2_id}/{slug}/info
- Match page (current): https://crex.com/cricket-live-score/{slug}-{matchKey} (no ``/info`` suffix — that path 404s)
"""

import json
import html
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data.database import get_db_connection
from src.data.venue_normalizer import venue_similarity, get_canonical_venue_name, normalize_venue_name as normalize_venue_global
from src.features.name_matcher import PlayerNameMatcher

logger = logging.getLogger(__name__)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class CREXPlayer:
    """Player data from CREX."""
    crex_id: str  # e.g., "92", "E9U" - extracted from player URL
    name: str  # Full name
    short_name: str  # Abbreviated name shown on cards
    role: str  # "Batter", "Bowler", "All Rounder", "WK"
    is_captain: bool = False
    is_wicketkeeper: bool = False
    is_overseas: bool = False
    db_player_id: Optional[int] = None  # Matched database player ID


@dataclass
class CREXTeam:
    """Team data from CREX."""
    crex_id: str  # e.g., "N0", "MY", "2F"
    name: str  # Full team name
    abbreviation: str  # Short code
    players: List[CREXPlayer] = field(default_factory=list)
    db_team_id: Optional[int] = None  # Matched database team ID


@dataclass
class CREXVenue:
    """Venue data from CREX."""
    name: str  # Full venue name
    city: str  # City (extracted from name if possible)
    db_venue_id: Optional[int] = None  # Matched database venue ID


@dataclass
class CREXVenueStats:
    """Venue statistics from CREX match info page."""
    matches_played: int = 0
    win_bat_first_pct: float = 0.0
    win_bowl_first_pct: float = 0.0
    avg_first_innings: float = 0.0
    avg_second_innings: float = 0.0
    highest_total: Optional[str] = None
    lowest_total: Optional[str] = None
    highest_chased: Optional[str] = None
    pace_wickets: int = 0
    spin_wickets: int = 0
    pace_pct: float = 0.0
    spin_pct: float = 0.0


@dataclass
class CREXMatch:
    """Match data from CREX."""
    crex_id: str  # Match ID from URL (e.g., "ZEE", "VI4")
    series_id: str  # Series ID from URL (e.g., "2BL", "1QU")
    slug: str  # URL slug
    title: str  # "Team1 vs Team2"
    team1_name: str
    team2_name: str
    team1_id: str  # CREX team ID
    team2_id: str  # CREX team ID
    match_type: str  # "4th Match", "Qualifier 2", "Final"
    series_name: str
    format_type: str  # "T20", "ODI", "TEST", "T10", "HUNDRED" (display)
    status: str  # "upcoming", "live", "completed"
    start_date: Optional[str] = None  # YYYY-MM-DD
    start_time: Optional[str] = None  # HH:MM AM/PM
    date_time_gmt: Optional[str] = None  # ISO format
    match_url: str = ''
    venue: Optional[CREXVenue] = None
    venue_stats: Optional[CREXVenueStats] = None
    gender: str = 'male'
    team1: Optional[CREXTeam] = None
    team2: Optional[CREXTeam] = None
    toss_winner: Optional[str] = None
    toss_decision: Optional[str] = None  # "bat" or "field"
    playing_xi_available: bool = False
    has_squads: bool = False


def format_type_to_model_format(format_type: str) -> str:
    """
    Map display format to model/simulation format.
    T10 and HUNDRED (100-ball) are treated as T20 for the simulator.
    """
    if not format_type:
        return 'T20'
    u = format_type.upper()
    if u in ('T20', 'T10', 'HUNDRED', '100'):
        return 'T20'
    if u == 'ODI':
        return 'ODI'
    if u in ('TEST', 'MATCH'):
        return 'TEST'
    return 'T20'


# Known List A / 50-over competitions (series name or slug substrings, lowercase).
# Used when CREX does not show an explicit "ODI" / "T20" label in the schedule or match text.
KNOWN_LIST_A_SERIES_STRINGS = frozenset([
    'ford trophy',
    'wncl',
    'womens national cricket league',
    "women's national cricket league",
    'marsh cup',
    'marsh one-day',
    'royal london cup',
    'royal london one-day',
])

KNOWN_FIRST_CLASS_SERIES_STRINGS = frozenset([
    'county championship',
    'sheffield shield',
    'ranji trophy',
    'plunket shield',
    'first class',
    'first-class',
    '4 day',
    '4-day',
    'four day',
    'four-day',
    'test series',
    'test match',
    'duleep trophy',
    'irani cup',
    'currie cup',
    'quaid-e-azam trophy',
    'logan cup',
])

# Exact strings from CrickAPI/CREX → conventional spelling in our UI (IDs unchanged).
# Example: PSL 2026 franchise is widely written "Rawalpindiz"; CREX uses "RawalPindiZ".
_CREX_TEAM_DISPLAY_NAME_FIXES = {
    'RawalPindiZ': 'Rawalpindiz',
}


def normalize_crex_team_display_name(name: str) -> str:
    """Normalize CREX/CrickAPI team labels for display. Does not alter ``crex_id`` lookups."""
    if not name:
        return name
    return _CREX_TEAM_DISPLAY_NAME_FIXES.get(name, name)


def _parse_explicit_format(text: str) -> Optional[str]:
    """
    Parse CREX's explicit format token from text (whole words only).
    Order of precedence: Test -> ODI -> T20I -> T20 -> T10 -> Hundred/100.
    Returns the first match or None.
    """
    if not text or not text.strip():
        return None
    text_lower = text.lower()
    # Word-boundary style: look for format as a distinct token (after space, comma, or digit)
    # Patterns: "30th ODI", "ODI, Ford Trophy", "40th T20", "1st Semi Final T20", "1st ODI"
    patterns = [
        (r'\btest\b', 'TEST'),
        (r'\bodi\b', 'ODI'),
        (r'\bt20i\b', 'T20'),
        (r'\bt20\b', 'T20'),
        (r'\bt10\b', 'T10'),
        (r'\bhundred\b', 'HUNDRED'),
        (r'\b100\b', 'HUNDRED'),
    ]
    for pattern, fmt in patterns:
        if re.search(pattern, text_lower):
            return fmt
    return None


# ============================================================================
# CREX Scraper Class
# ============================================================================

class CREXScraper:
    """
    Scraper for CREX cricket match data.
    
    Usage:
        scraper = CREXScraper()
        matches = scraper.get_schedule()
        match_details = scraper.get_match_details(matches[0].match_url)
    """
    
    BASE_URL = "https://crex.com"
    SCHEDULE_URL = f"{BASE_URL}/schedule"
    # SPA date-wise schedule uses this endpoint (see FixtureService in CREX bundles).
    CRICKAPI_GET_FIXTURE_URL = "https://crickapi.com/fixture/getFixture"
    # Angular TransferState used to embed rows under one of these keys inside
    # script#app-root-state. CREX migrated from crickapi.com to stats.crickapi.com
    # in early 2026; we keep both for compatibility.
    _FIXTURE_STATE_KEYS = (
        "https://stats.crickapi.com/fixture/getFixture",
        "https://crickapi.com/fixture/getFixture",
    )
    _FIXTURE_STATE_KEY = "https://crickapi.com/fixture/getFixture"
    
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
    }
    JSON_HEADERS = {
        'User-Agent': HEADERS['User-Agent'],
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': HEADERS['Accept-Language'],
        'Content-Type': 'application/json',
    }
    
    # Keywords to detect women's cricket
    # Note: Be careful with abbreviations - "WI" is West Indies, not Women's Indicator
    # Use patterns that are clearly women's cricket, not ambiguous abbreviations
    WOMEN_KEYWORDS = ['women', 'wbbl', 'wpl', "women's", 'wpsl', 'wt20', 'female', 'womens']
    # Suffix patterns for team names (e.g., "Australia-W", "IND-W")
    WOMEN_SUFFIXES = ['-w', ' w$', 'w$']  # -w or ending with W after space
    # Minimal country/region hints used for deterministic team1/team2 normalization.
    TEAM_COUNTRY_HINTS = {
        'india': 'india',
        'ind': 'india',
        'australia': 'australia',
        'aus': 'australia',
        'england': 'england',
        'eng': 'england',
        'pakistan': 'pakistan',
        'pak': 'pakistan',
        'new zealand': 'new zealand',
        'nz': 'new zealand',
        'south africa': 'south africa',
        'sa': 'south africa',
        'west indies': 'west indies',
        'wi': 'west indies',
        'sri lanka': 'sri lanka',
        'sl': 'sri lanka',
        'bangladesh': 'bangladesh',
        'ban': 'bangladesh',
        'afghanistan': 'afghanistan',
        'afg': 'afghanistan',
        'ireland': 'ireland',
        'ire': 'ireland',
        'nepal': 'nepal',
        'nep': 'nepal',
        'oman': 'oman',
        'oma': 'oman',
        'uae': 'united arab emirates',
        'united arab emirates': 'united arab emirates',
        'hong kong': 'hong kong',
        'hk': 'hong kong',
        'malaysia': 'malaysia',
        'mas': 'malaysia',
        'victoria': 'australia',
        'western australia': 'australia',
        'new south wales': 'australia',
        'queensland': 'australia',
        'tasmania': 'australia',
        'south australia': 'australia',
        'perth scorchers': 'australia',
        'adelaide strikers': 'australia',
        'melbourne stars': 'australia',
        'melbourne renegades': 'australia',
        'sydney thunder': 'australia',
        'sydney sixers': 'australia',
        'brisbane heat': 'australia',
        'hobart hurricanes': 'australia',
    }
    VENUE_LOCATION_HINTS = {
        'adelaide': 'australia',
        'perth': 'australia',
        'waca': 'australia',
        'melbourne': 'australia',
        'sydney': 'australia',
        'brisbane': 'australia',
        'hobart': 'australia',
        'canberra': 'australia',
        'auckland': 'new zealand',
        'wellington': 'new zealand',
        'christchurch': 'new zealand',
        'lahore': 'pakistan',
        'karachi': 'pakistan',
        'rawalpindi': 'pakistan',
        'mumbai': 'india',
        'delhi': 'india',
        'kolkata': 'india',
        'chennai': 'india',
        'bangalore': 'india',
        'hyderabad': 'india',
        'dubai': 'united arab emirates',
        'abu dhabi': 'united arab emirates',
        'sharjah': 'united arab emirates',
        'london': 'england',
        'manchester': 'england',
        'birmingham': 'england',
        'johannesburg': 'south africa',
        'cape town': 'south africa',
        'durban': 'south africa',
    }
    VENUE_HOME_TEAM_HINTS = {
        'waca': ['western australia', 'perth scorchers', 'wa'],
        'perth': ['western australia', 'perth scorchers', 'wa'],
        'adelaide': ['south australia', 'adelaide strikers', 'australia'],
        'melbourne': ['victoria', 'melbourne stars', 'melbourne renegades'],
        'sydney': ['new south wales', 'sydney thunder', 'sydney sixers'],
        'brisbane': ['queensland', 'brisbane heat'],
        'hobart': ['tasmania', 'hobart hurricanes'],
    }
    
    # Process-wide cache of CREX series_id (sf / f_key) → series name. Populated
    # opportunistically from any CREX page (schedule, /series, individual match)
    # so that one fetch's mapping enriches every later request in the same run.
    _series_name_cache: Dict[str, str] = {}

    def __init__(self, request_delay: float = 1.0):
        """
        Initialize scraper.
        
        Args:
            request_delay: Seconds to wait between requests (rate limiting)
        """
        self.request_delay = request_delay
        self._last_request_time = 0
        self._name_matcher = None
        self._warnings = []  # Collects warnings during team/venue matching
    
    def _rate_limit(self):
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)
        self._last_request_time = time.time()
    
    def parse_url_team_codes(self, match_url: str) -> dict:
        """
        Parse team codes from URL for verification.
        
        URL format: .../scoreboard/{match_id}/{series_id}/{match_type}/{team1_id}/{team2_id}/{slug}/info
        Slug format: team1-vs-team2-match-type-series-name
        
        Returns:
            dict with 'team1_id', 'team2_id', 'team1_slug', 'team2_slug', 'slug'
        """
        url_path = match_url.replace('https://crex.com/', '').replace('http://crex.com/', '')
        parts = url_path.strip('/').split('/')
        
        result = {
            'team1_id': parts[4] if len(parts) > 4 else '',
            'team2_id': parts[5] if len(parts) > 5 else '',
            'slug': parts[6] if len(parts) > 6 else '',
            'team1_slug': '',
            'team2_slug': '',
        }
        
        # Parse team codes from slug (e.g., "ahw-vs-wbw-final-womens-super-smash-2025-26")
        slug = result['slug']
        vs_match = re.match(r'^([a-z0-9-]+?)-vs-([a-z0-9-]+?)-', slug, re.I)
        if vs_match:
            result['team1_slug'] = vs_match.group(1).upper()
            result['team2_slug'] = vs_match.group(2).upper()
        
        return result
    
    def _fetch(self, url: str, timeout: int = 15) -> Optional[str]:
        """
        Fetch a URL with rate limiting and error handling.
        
        Args:
            url: URL to fetch
            timeout: Request timeout in seconds
            
        Returns:
            HTML content or None on error
        """
        self._rate_limit()
        
        try:
            response = requests.get(url, headers=self.HEADERS, timeout=timeout)
            response.raise_for_status()
            return response.text
        except requests.RequestException as e:
            logger.error(f"Failed to fetch {url}: {e}")
            return None

    def _post_json(self, url: str, payload: dict, timeout: int = 25):
        """
        POST JSON with rate limiting. Returns parsed JSON or None on failure.
        """
        self._rate_limit()
        try:
            response = requests.post(url, headers=self.JSON_HEADERS, json=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error(f"Failed to POST {url}: {e}")
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON from {url}: {e}")
        return None

    @staticmethod
    def _flatten_get_fixture_response(data) -> List[dict]:
        """Normalize crickapi.com (list) or oc.crickapi.com (date-keyed dict) responses."""
        if isinstance(data, list):
            out = []
            for item in data:
                if isinstance(item, dict):
                    out.append(item)
            return out
        if isinstance(data, dict):
            if 'httpStatus' in data or 'errcode' in data:
                return []
            out: List[dict] = []
            for v in data.values():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            out.append(item)
                elif isinstance(v, dict):
                    out.append(v)
            return out
        return []

    def _fetch_schedule_fixture_rows(self, max_pages: int = 12) -> List[dict]:
        """
        Pull date-wise fixtures from CrickAPI (same contract as CREX web app, wise='1').
        Paginates until an empty page or only duplicates vs prior pages.
        """
        # Future: batch team/series name resolution (map/check endpoints) when upstream
        # stops sending team1/team2 on rows; v1 uses team fkeys in titles when names absent.
        accumulated: List[dict] = []
        seen_ids: set = set()
        for page in range(max_pages):
            payload = {
                'tl': [0, 0, 0],
                'type': '',
                'page': page,
                'wise': '1',
                'lang': 'en',
                'formatType': '',
            }
            data = self._post_json(self.CRICKAPI_GET_FIXTURE_URL, payload)
            if data is None:
                break
            flat = self._flatten_get_fixture_response(data)
            if not flat:
                break
            new_rows = 0
            for fx in flat:
                row_id = fx.get('mf') or fx.get('nf') or fx.get('id')
                if row_id is None:
                    continue
                key = str(row_id)
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                accumulated.append(fx)
                new_rows += 1
            if new_rows == 0:
                break
        return accumulated

    def _resolve_crickapi_format_type(self, fx: dict) -> str:
        """Derive T20 / ODI / … from ``fo``/``formats`` strings, then CrickAPI ``ft`` enum."""
        fmt_raw = fx.get('formats') or fx.get('fo')
        if isinstance(fmt_raw, str):
            fmt_l = fmt_raw.strip().lower()
            if fmt_l in ('', 'null'):
                fmt_l = ''
        else:
            fmt_l = ''
        if fmt_l:
            if fmt_l in ('one day', 'list a', 'oda'):
                return 'ODI'
            if 'test' in fmt_l:
                return 'TEST'
            if 't10' in fmt_l:
                return 'T10'
            if '100' in fmt_l or 'hundred' in fmt_l:
                return 'HUNDRED'
            if 't20' in fmt_l:
                return 'T20'
            if 'odi' in fmt_l:
                return 'ODI'
            # CrickAPI uses fo="Match" for first-class / multi-day fixtures
            if fmt_l == 'match':
                ft = fx.get('ft')
                if ft == 3:
                    return 'TEST'
                series_name = (fx.get('n') or fx.get('seriesShortName') or '').lower()
                if any(kw in series_name for kw in KNOWN_FIRST_CLASS_SERIES_STRINGS):
                    return 'TEST'
                return 'TEST'  # "Match" with no other context defaults to first-class
            if isinstance(fmt_raw, str) and fmt_raw.strip():
                return fmt_raw.strip().upper()
            return 'T20'
        ft = fx.get('ft')
        if isinstance(ft, int):
            if ft == 1:
                return 'ODI'
            if ft == 2:
                return 'T20'
            if ft == 3:
                return 'TEST'
        return 'T20'

    def _crickapi_row_status(self, fx: dict) -> str:
        """Map CrickAPI ``status`` / ``result`` to upcoming | live | completed."""
        st = fx.get('status')
        if st == 1:
            return 'live'
        result = fx.get('result')
        if isinstance(result, str) and result.strip():
            return 'completed'
        st_text = (fx.get('statusText') or '').lower()
        if st_text == 'live':
            return 'live'
        if st == 2:
            return 'completed'
        return 'upcoming'

    def _detect_gender(self, text: str) -> str:
        """Detect gender from team/series names."""
        text_lower = text.lower()
        
        # Check for clear women's keywords
        if any(kw in text_lower for kw in self.WOMEN_KEYWORDS):
            return 'female'
        
        # Check for women's team suffixes like "AUS-W", "IND W", "Australia W"
        # But NOT "WI" (West Indies) or standalone "W" in middle of text
        import re
        # Pattern: word boundary followed by -w or space+w at end of a team name segment
        # Examples that SHOULD match: "aus-w", "ind-w", "australia w vs bhutan w"
        # Examples that should NOT match: "wi", "west indies", "w south africa"
        if re.search(r'\b[a-z]+-w\b', text_lower):  # e.g., "aus-w", "bhu-w"
            return 'female'
        if re.search(r'\b[a-z]+\s+w\s+vs\b', text_lower):  # e.g., "australia w vs"
            return 'female'
        if re.search(r'\bvs\s+[a-z]+\s+w\b', text_lower):  # e.g., "vs bhutan w"
            return 'female'
        
        return 'male'
    
    def _extract_city_from_venue(self, venue_name: str) -> str:
        """Extract city from venue name like 'The Wanderers Stadium, Johannesburg'."""
        if ',' in venue_name:
            return venue_name.split(',')[-1].strip()
        return ''

    def _canonical_team_country(self, team_name: str, team_id: str) -> Optional[str]:
        """Infer a team's country from known labels/abbreviations."""
        parts = [
            (team_name or '').lower().strip(),
            (team_id or '').lower().strip(),
        ]
        cleaned_parts = []
        for value in parts:
            if not value:
                continue
            cleaned = value
            cleaned = re.sub(r'\s+a\s+women$', '', cleaned)
            cleaned = re.sub(r'\s+women$', '', cleaned)
            cleaned = re.sub(r'\s+a$', '', cleaned)
            cleaned = re.sub(r'-a$', '', cleaned)
            cleaned = re.sub(r'-w$', '', cleaned)
            cleaned_parts.append(cleaned)
        for value in cleaned_parts:
            if value in self.TEAM_COUNTRY_HINTS:
                return self.TEAM_COUNTRY_HINTS[value]
            for hint, country in self.TEAM_COUNTRY_HINTS.items():
                if hint in value:
                    return country
        return None

    def _canonical_venue_country(self, venue_name: Optional[str], venue_city: Optional[str] = None) -> Optional[str]:
        """Infer venue country from venue text/city hints."""
        haystack = ' '.join(
            x.lower().strip() for x in [venue_name or '', venue_city or ''] if x and x.strip()
        )
        if not haystack:
            return None
        for hint, country in self.VENUE_LOCATION_HINTS.items():
            if hint in haystack:
                return country
        return None

    def _normalize_team_order(
        self,
        team1_name: str,
        team2_name: str,
        team1_id: str,
        team2_id: str,
        venue_name: Optional[str],
        venue_city: Optional[str] = None,
    ) -> Tuple[str, str, str, str]:
        """
        Keep team ordering deterministic using venue-country inference.
        If exactly one team matches venue country, place that team as team1.
        """
        venue_country = self._canonical_venue_country(venue_name, venue_city)
        if not venue_country:
            return team1_name, team2_name, team1_id, team2_id

        team1_country = self._canonical_team_country(team1_name, team1_id)
        team2_country = self._canonical_team_country(team2_name, team2_id)

        if team1_country == venue_country and team2_country != venue_country:
            return team1_name, team2_name, team1_id, team2_id
        if team2_country == venue_country and team1_country != venue_country:
            logger.info(
                "Reordered teams by venue-country inference: "
                f"{team1_name} vs {team2_name} -> {team2_name} vs {team1_name} "
                f"(venue_country={venue_country})"
            )
            return team2_name, team1_name, team2_id, team1_id

        # If both teams map to the same country, use venue-to-team hints for domestic fixtures.
        if team1_country and team1_country == team2_country:
            haystack = ' '.join(
                x.lower().strip() for x in [venue_name or '', venue_city or ''] if x and x.strip()
            )
            t1 = (team1_name or '').lower()
            t2 = (team2_name or '').lower()
            for venue_hint, home_tokens in self.VENUE_HOME_TEAM_HINTS.items():
                if venue_hint not in haystack:
                    continue
                t1_hit = any(tok in t1 for tok in home_tokens)
                t2_hit = any(tok in t2 for tok in home_tokens)
                if t2_hit and not t1_hit:
                    logger.info(
                        "Reordered teams by venue domestic hint: "
                        f"{team1_name} vs {team2_name} -> {team2_name} vs {team1_name} "
                        f"(venue_hint={venue_hint})"
                    )
                    return team2_name, team1_name, team2_id, team1_id
                if t1_hit and not t2_hit:
                    return team1_name, team2_name, team1_id, team2_id
        return team1_name, team2_name, team1_id, team2_id
    
    def _clean_repeated_venue(self, venue_name: str) -> str:
        """
        Clean venue names that have been repeated due to CREX rendering quirks.
        
        e.g., "Bangkok Terdthai Cricket Ground, Bangkok Terdthai Cricket Ground, Bangkok"
        should become "Terdthai Cricket Ground, Bangkok"
        """
        if not venue_name:
            return venue_name
        
        venue_keywords = ['Stadium', 'Ground', 'Gardens', 'Oval', 'Arena', 'Park', 'Reserve',
                          'Centre', 'Center', 'Field', 'Academy', 'Club', 'Complex',
                          'International Cricket Ground']
        
        for keyword in venue_keywords:
            first_pos = venue_name.find(keyword)
            if first_pos >= 0:
                after_keyword = first_pos + len(keyword)
                # Look for city after the keyword (e.g., ", Bangkok")
                # Use a non-greedy match that stops at the next uppercase word
                # (which would be the start of a repeated venue name)
                city_match = re.match(r',\s*[A-Za-z\s\-]+?(?=\s+[A-Z]|$)', venue_name[after_keyword:])
                if city_match:
                    end_pos = after_keyword + len(city_match.group())
                else:
                    end_pos = after_keyword
                # Check if there's more venue text repeated after this
                remaining = venue_name[end_pos:].strip()
                if remaining and any(kw in remaining for kw in venue_keywords):
                    # There's a repeated venue. Take just the first occurrence.
                    venue_name = venue_name[:end_pos].strip()
                
                # Check for stray prefix before the venue name
                # e.g., "AM Terdthai...", "PM Willowmoore...", "Bangkok Terdthai..."
                before_venue = venue_name[:first_pos].strip()
                if before_venue:
                    city = self._extract_city_from_venue(venue_name)
                    # Strip common CREX prefixes (AM/PM time indicators, short codes)
                    before_clean = re.sub(r'^(AM|PM)\s*', '', before_venue, flags=re.I).strip()
                    # If what's left before the venue keyword is just the city name, strip it.
                    # Guard: only strip if the proposed result has a distinctive name before
                    # the keyword. Without this, "PM Adelaide Oval, Adelaide" would strip
                    # "PM Adelaide" → "Oval, Adelaide" (wrong — "Adelaide" is part of the name).
                    if before_clean and city and before_clean.lower() == city.lower():
                        proposed = venue_name[first_pos:].strip()
                        proposed_before_kw = proposed[:proposed.find(keyword)].strip()
                        if proposed_before_kw:
                            venue_name = proposed
                    elif not before_clean:
                        # Only AM/PM prefix was there, already handled by normalize
                        pass
                break
        
        # Strip AM/PM time prefix that sometimes leaks into the venue name
        venue_name = re.sub(r'^(AM|PM)\s+', '', venue_name).strip()
        
        # Final check: if venue starts with city name (from previous repetition),
        # e.g., "Bangkok Terdthai Cricket Ground, Bangkok" -> strip the leading "Bangkok "
        # BUT only strip if the city prefix is truly redundant. Don't strip if the city
        # name IS part of the proper venue name (e.g., "Sydney Cricket Ground",
        # "Melbourne Cricket Ground", "Eden Gardens").
        # We detect this by checking if what remains after stripping is purely generic
        # venue words -- if so, the city is part of the name and must stay.
        generic_venue_words = {
            'cricket', 'international', 'sports', 'national', 'provincial',
            'municipal', 'city', 'regional', 'central', 'new', 'old', 'the',
        }
        generic_venue_words.update(kw.lower() for kw in venue_keywords)
        
        if ',' in venue_name:
            city = venue_name.split(',')[-1].strip()
            if city and venue_name.lower().startswith(city.lower() + ' '):
                stripped = venue_name[len(city):].strip()
                # Check if stripped text (before city suffix) is all generic venue words
                name_part = stripped.split(',')[0].strip()  # "Cricket Ground"
                words = [w.lower() for w in name_part.split() if w.strip()]
                all_generic = all(w in generic_venue_words for w in words)
                if not all_generic:
                    # There's a unique name in there -> safe to strip city prefix
                    # e.g., "Bangkok Terdthai Cricket Ground" -> "Terdthai Cricket Ground"
                    venue_name = stripped
                # else: city IS part of the venue name, don't strip
                # e.g., "Sydney Cricket Ground" stays as is
        
        return venue_name
    
    def _parse_crex_datetime(self, date_str: str, time_str: Optional[str] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Parse CREX date/time formats.
        
        CREX is based in India, so all times are in IST (UTC+5:30).
        We convert to UTC for date_time_gmt.
        
        Args:
            date_str: e.g., "Saturday, 24 January, 10:00 AM" or "Friday, 23 January"
            time_str: Optional separate time string
            
        Returns:
            (start_date YYYY-MM-DD, start_time HH:MM AM/PM in IST, date_time_gmt ISO in UTC)
        """
        try:
            # Try to extract time from date_str if it contains it
            time_match = re.search(r'(\d{1,2}:\d{2}\s*(?:AM|PM))', date_str, re.I)
            if time_match:
                time_str = time_match.group(1)
                date_str = date_str[:time_match.start()].strip().rstrip(',')
            
            # Parse date: "Saturday, 24 January" or "Friday, 23 January"
            # Remove day name
            date_str = re.sub(r'^[A-Za-z]+,\s*', '', date_str)
            
            # Try different date formats
            current_year = datetime.now().year
            
            # "24 January" format
            date_match = re.match(r'(\d{1,2})\s+([A-Za-z]+)', date_str)
            if date_match:
                day = int(date_match.group(1))
                month_name = date_match.group(2)
                
                # Parse month
                try:
                    dt = datetime.strptime(f"{day} {month_name} {current_year}", "%d %B %Y")
                except ValueError:
                    dt = datetime.strptime(f"{day} {month_name} {current_year}", "%d %b %Y")
                
                # If date is in the past (more than 30 days ago), assume next year
                if dt < datetime.now() - timedelta(days=30):
                    dt = dt.replace(year=current_year + 1)
                
                start_date = dt.strftime("%Y-%m-%d")
                
                # Parse time if available (CREX times are in IST = UTC+5:30)
                start_time = None
                date_time_gmt = None
                
                if time_str:
                    start_time = time_str.strip()
                    try:
                        time_obj = datetime.strptime(time_str.strip(), "%I:%M %p")
                        dt = dt.replace(hour=time_obj.hour, minute=time_obj.minute)
                        
                        # Convert IST to UTC (subtract 5 hours 30 minutes)
                        # IST is UTC+5:30
                        dt_utc = dt - timedelta(hours=5, minutes=30)
                        date_time_gmt = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
                    except ValueError:
                        pass
                
                return start_date, start_time, date_time_gmt
        
        except Exception as e:
            logger.debug(f"Failed to parse date/time '{date_str}' / '{time_str}': {e}")
        
        return None, None, None

    def _decode_crex_app_root_state(self, raw: str) -> Optional[dict]:
        """
        Parse CREX ``script#app-root-state`` JSON. The site uses HTML-like entities
        (`&q;` → ", `&s;` → ', ``\\&q;`` → escaped quote) instead of plain JSON.
        """
        if not raw or not raw.strip():
            return None
        try:
            s = raw.replace('&s;', "'")
            s = re.sub(r'\\&q;', r'\"', s)
            s = s.replace('&q;', '"')
            return json.loads(s)
        except json.JSONDecodeError as e:
            logger.warning(f"Could not decode CREX app-root-state JSON: {e}")
            return None

    @staticmethod
    def _clean_commentary_markup(raw: str) -> str:
        """Convert CREX pseudo-HTML markup into plain text."""
        if not raw:
            return ''
        text = raw.replace('&l;', '<').replace('&g;', '>')
        text = html.unescape(text)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _players_from_squad_text(self, players_csv: str) -> List[CREXPlayer]:
        """Build player rows from a comma-separated squad list."""
        players: List[CREXPlayer] = []
        if not players_csv:
            return players
        for idx, raw in enumerate(players_csv.split(','), start=1):
            token = raw.strip()
            if not token:
                continue
            is_captain = '(c)' in token.lower()
            is_wicketkeeper = '(wk)' in token.lower()
            clean_name = re.sub(r'\((?:c|wk)\)', '', token, flags=re.I).strip()
            clean_name = re.sub(r'\s+', ' ', clean_name)
            if not clean_name:
                continue
            players.append(
                CREXPlayer(
                    crex_id=f'state-{idx}',
                    name=clean_name,
                    short_name=clean_name.split()[0],
                    role='WK' if is_wicketkeeper else 'Batter',
                    is_captain=is_captain,
                    is_wicketkeeper=is_wicketkeeper,
                )
            )
        return players

    def _extract_squads_from_embedded_state(
        self,
        soup: BeautifulSoup,
        team1_name: str,
        team2_name: str,
        team1_id: str,
        team2_id: str,
    ) -> Tuple[Optional[CREXTeam], Optional[CREXTeam]]:
        """
        Fallback squad extraction from embedded app state commentary.

        Some live CREX pages omit player profile links in the initial DOM.
        """
        script = soup.find('script', id='app-root-state')
        if not script or not script.string:
            return None, None
        state = self._decode_crex_app_root_state(script.string)
        if not isinstance(state, dict):
            return None, None

        squad_text_by_team: Dict[str, str] = {}

        def collect_from_text(raw_text: Optional[str]) -> None:
            if not isinstance(raw_text, str) or 'squad' not in raw_text.lower():
                return
            text = self._clean_commentary_markup(raw_text)
            m = re.search(r'([A-Za-z][A-Za-z\s\-]+?)\s+Squad\s*:\s*(.+)$', text, re.I)
            if not m:
                return
            label = normalize_crex_team_display_name(m.group(1).strip())
            players_csv = m.group(2).strip()
            if players_csv:
                squad_text_by_team[label] = players_csv

        for value in state.values():
            if isinstance(value, list):
                for item in value:
                    if not isinstance(item, dict):
                        continue
                    collect_from_text(item.get('c'))
                    commentary = item.get('commentary')
                    if isinstance(commentary, dict):
                        collect_from_text(commentary.get('c'))
            elif isinstance(value, dict):
                collect_from_text(value.get('c'))
                data = value.get('data')
                if isinstance(data, dict):
                    collect_from_text(data.get('c'))
                commentary = value.get('commentary')
                if isinstance(commentary, dict):
                    collect_from_text(commentary.get('c'))
                firebase_data = value.get('firebaseData')
                if isinstance(firebase_data, list):
                    for entry in firebase_data:
                        if not isinstance(entry, dict):
                            continue
                        c = entry.get('commentary')
                        if isinstance(c, dict):
                            collect_from_text(c.get('c'))

        if not squad_text_by_team:
            return None, None

        def choose_players(target_team: str) -> Optional[List[CREXPlayer]]:
            target_norm = normalize_venue_global(target_team).lower()
            best_label = None
            best_score = 0.0
            for label, players_csv in squad_text_by_team.items():
                score = venue_similarity(target_norm, normalize_venue_global(label).lower())
                if score > best_score:
                    best_score = score
                    best_label = label
            if not best_label or best_score < 0.45:
                return None
            return self._players_from_squad_text(squad_text_by_team[best_label])

        team1_players = choose_players(team1_name)
        team2_players = choose_players(team2_name)

        team1 = (
            CREXTeam(crex_id=team1_id, name=normalize_crex_team_display_name(team1_name), abbreviation=team1_id, players=team1_players)
            if team1_players else None
        )
        team2 = (
            CREXTeam(crex_id=team2_id, name=normalize_crex_team_display_name(team2_name), abbreviation=team2_id, players=team2_players)
            if team2_players else None
        )
        return team1, team2

    def _normalize_crex_live_score_url(self, url_or_path: str) -> str:
        """
        Build a fetchable cricket-live-score URL.

        Schedule links use ``...-match-updates-{key}``; the live page responds on
        ``...-{key}``. Appending ``/info`` returns 404 for these routes.
        """
        href = url_or_path.strip()
        if href.startswith('http'):
            parsed = urlparse(href)
            if parsed.netloc and 'crex.com' not in parsed.netloc:
                return href
            path = parsed.path or '/'
        else:
            path = href if href.startswith('/') else f'/{href}'
        path = path.rstrip('/')
        if path.endswith('/info'):
            path = path[:-len('/info')]
        path = re.sub(r'-match-updates-([A-Za-z0-9]+)$', r'-\1', path)
        return urljoin(self.BASE_URL, path)

    def _parse_schedule_from_embedded_state(
        self, soup: BeautifulSoup, formats: Optional[List[str]]
    ) -> List[CREXMatch]:
        """Read fixtures from script#app-root-state (current CREX SSR)."""
        script = soup.find('script', id='app-root-state')
        if not script or not script.string:
            return []
        state = self._decode_crex_app_root_state(script.string)
        if not state:
            return []
        rows: List[dict] = []
        for key in self._FIXTURE_STATE_KEYS:
            value = state.get(key)
            if isinstance(value, list) and value:
                rows = value
                break
        if not rows:
            return []
        # Schedule SSR rows arrive fully populated (incl. series name `n`); seed the
        # in-process series cache so later enrichment of API-fetched rows is free.
        self._update_series_cache_from_rows(rows)
        # Also harvest mappings exposed alongside the schedule (e.g.
        # getHomeMapDatadatewise → s field) for sf→name pairs not present in rows.
        self._update_series_cache_from_state(state)
        return self._rows_to_schedule_matches(rows, formats)

    def _fixture_row_to_schedule_match(self, fx: dict) -> Optional[CREXMatch]:
        """Map one ``getFixture`` row (SSR or CrickAPI JSON) to :class:`CREXMatch`."""
        match_key = fx.get('mf') or fx.get('nf') or fx.get('matchFkey') or ''
        if not match_key:
            return None
        match_key = str(match_key).strip()

        link = (fx.get('link') or '').strip()
        if not link or 'cricket-live-score' not in link:
            link = f'/cricket-live-score/match-updates-{match_key}'

        series_id = str(fx.get('sf') or '')
        team1_id = str(fx.get('t1f') or fx.get('team1fkey') or '')
        team2_id = str(fx.get('t2f') or fx.get('team2fkey') or '')
        team1_name = normalize_crex_team_display_name((fx.get('team1') or '').strip())
        team2_name = normalize_crex_team_display_name((fx.get('team2') or '').strip())
        series_name = (fx.get('n') or fx.get('seriesShortName') or '').strip()

        gn = fx.get('global_num')
        if isinstance(gn, dict) and gn.get('fr'):
            fri = (gn.get('fri') or '').lstrip('^')
            fr_name = normalize_crex_team_display_name(str(gn.get('fr')).strip())
            if fri and team2_id and fri == team2_id:
                team2_name = fr_name
            elif fri and team1_id and fri == team1_id:
                team1_name = fr_name

        # Try team variant resolver for missing names (preserves distinctions like A-teams)
        if (not team1_name and team1_id) or (not team2_name and team2_id):
            try:
                from src.data.team_variant_resolver import CREXTeamVariantResolver
                resolver = CREXTeamVariantResolver()
                
                # Determine gender for variant lookup
                g = fx.get('g')
                gender = 'female' if g == 0 else 'male'
                
                if not team1_name and team1_id:
                    variant = resolver.resolve_team(team1_id, gender)
                    if variant:
                        team1_name = variant.full_name  # Use full variant name (e.g., "Hong Kong A")
                
                if not team2_name and team2_id:
                    variant = resolver.resolve_team(team2_id, gender)
                    if variant:
                        team2_name = variant.full_name  # Use full variant name (e.g., "Malaysia A")
                    
            except ImportError:
                logger.debug("Team variant resolver not available")
            except Exception as e:
                logger.debug(f"Team variant lookup failed: {e}")

        # Final fallback to fkeys (preserves existing behavior)
        if not team1_name and team1_id:
            team1_name = team1_id
        if not team2_name and team2_id:
            team2_name = team2_id

        format_type = self._resolve_crickapi_format_type(fx)
        explicit = _parse_explicit_format(f'{team1_name} {team2_name} {series_name}')
        if explicit:
            format_type = explicit

        status = self._crickapi_row_status(fx)

        match_nums = (fx.get('matchNums') or '').strip()
        mn = (fx.get('mn') or '').strip()
        if match_nums:
            match_type = f'{match_nums} Match'
        elif mn:
            match_type = f'{mn} Match'
        else:
            match_type = 'Match'

        path_slug = link.split('?')[0].rstrip('/').rsplit('/', 1)[-1]
        slug = re.sub(r'-match-updates-([A-Za-z0-9]+)$', r'-\1', path_slug)

        start_date: Optional[str] = None
        start_time: Optional[str] = None
        date_time_gmt: Optional[str] = None
        date_s = fx.get('date')
        if isinstance(date_s, str) and date_s.strip():
            try:
                dt = datetime.strptime(date_s.strip(), '%m/%d/%Y')
                start_date = dt.strftime('%Y-%m-%d')
            except ValueError:
                try:
                    dt = datetime.strptime(date_s.strip(), '%d/%m/%Y')
                    start_date = dt.strftime('%Y-%m-%d')
                except ValueError:
                    pass
        start_time = (fx.get('startTimeText') or '').strip() or None
        t_ms = fx.get('t')
        if isinstance(t_ms, (int, float)):
            dt_utc = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc)
            date_time_gmt = dt_utc.strftime('%Y-%m-%dT%H:%M:%SZ')
            if not start_date:
                start_date = dt_utc.strftime('%Y-%m-%d')

        g = fx.get('g')
        if g == 0:
            gender = 'female'
        elif g == 1:
            gender = 'male'
        else:
            gender = self._detect_gender(f'{team1_name} {team2_name} {series_name}')

        # Guard against occasional upstream gender flag mistakes on women's fixtures.
        # If teams/series explicitly indicate women's cricket, force female.
        inferred_gender = self._detect_gender(f'{team1_name} {team2_name} {series_name}')
        if inferred_gender == 'female':
            gender = 'female'

        venue = None
        vname = (fx.get('venue') or '').strip()
        if vname:
            venue = CREXVenue(name=vname, city=self._extract_city_from_venue(vname))

        team1_name, team2_name, team1_id, team2_id = self._normalize_team_order(
            team1_name,
            team2_name,
            team1_id,
            team2_id,
            venue.name if venue else None,
            venue.city if venue else None,
        )

        title = f'{team1_name} vs {team2_name}' if team1_name and team2_name else slug.replace('-', ' ').title()

        match_url = self._normalize_crex_live_score_url(link)

        return CREXMatch(
            crex_id=str(match_key),
            series_id=series_id,
            slug=slug,
            title=title,
            team1_name=team1_name,
            team2_name=team2_name,
            team1_id=team1_id,
            team2_id=team2_id,
            match_type=match_type,
            series_name=series_name,
            format_type=format_type,
            status=status,
            start_date=start_date,
            start_time=start_time,
            date_time_gmt=date_time_gmt,
            match_url=match_url,
            venue=venue,
            gender=gender,
        )

    def _parse_schedule_from_dom(
        self, soup: BeautifulSoup, formats: Optional[List[str]]
    ) -> List[CREXMatch]:
        """Legacy: walk DOM for ``/scoreboard/`` links (older CREX HTML)."""
        from bs4 import NavigableString

        matches: List[CREXMatch] = []
        date_pattern = re.compile(
            r'^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,?\s+\d{1,2}\s+[A-Za-z]+(?:\s+\d{4})?$',
            re.I,
        )
        current_date = None
        match_hrefs_seen: set = set()
        for element in soup.body.descendants if soup.body else []:
            if isinstance(element, NavigableString):
                text = str(element).strip()
                if date_pattern.match(text):
                    current_date = text
            elif hasattr(element, 'name') and element.name == 'a':
                href = element.get('href', '')
                if '/scoreboard/' in href and href not in match_hrefs_seen:
                    match_hrefs_seen.add(href)
                    match = self._parse_schedule_entry(element, href, current_date)
                    if match:
                        if formats:
                            model_fmt = format_type_to_model_format(match.format_type)
                            if match.format_type not in formats and model_fmt not in formats:
                                continue
                        matches.append(match)
        return matches

    # =========================================================================
    # Schedule Parsing
    # =========================================================================
    
    def get_schedule(self, formats: List[str] = None, hours_ahead: int = 36, hours_behind: int = 3) -> List[CREXMatch]:
        """
        Get upcoming matches from CREX schedule page with time window filtering.
        
        Args:
            formats: List of formats to include, e.g., ['T20', 'ODI']. None = all.
            hours_ahead: Only include matches starting within this many hours (default 36)
            hours_behind: Also include matches from this many hours ago (for in-progress, default 3)
            
        Returns:
            List of CREXMatch objects with basic info, filtered by time window
        """
        # Get all matches first
        matches = self._get_all_schedule_matches(formats)
        
        # Apply time window filtering  
        matches = self._filter_by_time_window(matches, hours_ahead, hours_behind)
        
        # Enhance team names with optimized performance
        matches = self.enhance_team_names_optimized(matches)
        
        logger.info(f"Found {len(matches)} matches from CREX schedule (window: -{hours_behind}h to +{hours_ahead}h)")
        return matches
    
    def _get_all_schedule_matches(self, formats: List[str] = None) -> List[CREXMatch]:
        """Get all matches from schedule without time filtering (internal method).

        We always parse the SSR `app-root-state` first because its rows are fully
        populated (incl. series name `n`); the paginated CrickAPI POST returns
        every fixture but strips `n`, so the SSR pass primes our series cache for
        the API rows that follow.
        """
        html = self._fetch(self.SCHEDULE_URL)
        soup = BeautifulSoup(html, 'html.parser') if html else None

        ssr_matches: List[CREXMatch] = []
        if soup:
            ssr_matches = self._parse_schedule_from_embedded_state(soup, formats)

        api_rows = self._fetch_schedule_fixture_rows()
        api_matches = self._rows_to_schedule_matches(api_rows, formats)

        # Merge: prefer SSR rows where available (richer fields), then fold in
        # any API-only matches keyed by crex_id.
        seen: set = set()
        matches: List[CREXMatch] = []
        for m in ssr_matches:
            if m.crex_id and m.crex_id not in seen:
                seen.add(m.crex_id)
                matches.append(m)
        for m in api_matches:
            if m.crex_id and m.crex_id not in seen:
                seen.add(m.crex_id)
                matches.append(m)

        # Final DOM fallback only if everything else came up empty.
        if not matches and soup:
            matches = self._parse_schedule_from_dom(soup, formats)

        # Enrich matches with series names from CREX series directory
        self._enrich_series_names(matches)

        return matches

    def _update_series_cache_from_rows(self, rows: List[dict]) -> int:
        """Harvest sf → series_name from any iterable of fixture rows.

        SSR-rendered schedule/match pages embed full fixtures with the `n`
        (series name) field populated; the CrickAPI POST fallback does not.
        Caching from SSR avoids a second network round-trip for those series.
        """
        added = 0
        for fx in rows:
            if not isinstance(fx, dict):
                continue
            sf = str(fx.get('sf') or fx.get('f_key') or '').strip()
            name = (fx.get('n') or fx.get('seriesShortName') or fx.get('sn') or '').strip()
            if sf and name and sf not in self._series_name_cache:
                self._series_name_cache[sf] = name
                added += 1
        return added

    def _update_series_cache_from_state(self, state: dict) -> int:
        """Harvest sf → name from any `getHomeMapData*` block exposing an `s` list.

        CREX ships several mapping endpoints (datewise / serieswise / homeSeries
        / liveparsing / matchinfo) whose payloads share a common ``{s: [{f_key, n, sn}], ...}``
        shape. Pulling them all keeps the cache fresh regardless of which page
        we landed on.
        """
        if not isinstance(state, dict):
            return 0
        added = 0
        for key, value in state.items():
            if 'getHomeMapData' not in key or not isinstance(value, dict):
                continue
            s_list = value.get('s')
            if not isinstance(s_list, list):
                continue
            for s in s_list:
                if not isinstance(s, dict):
                    continue
                sf = str(s.get('f_key') or s.get('sf') or '').strip()
                name = (s.get('n') or s.get('sn') or '').strip()
                if sf and name and sf not in self._series_name_cache:
                    self._series_name_cache[sf] = name
                    added += 1
        return added

    def _fetch_series_name_map(self) -> Dict[str, str]:
        """
        Fetch series fkey → name mappings from the CREX series page embedded JSON.
        Uses the same app-root-state approach that works for teams.
        """
        try:
            html = self._fetch(f"{self.BASE_URL}/series")
            if not html:
                return dict(self._series_name_cache)

            soup = BeautifulSoup(html, 'html.parser')
            script = soup.find('script', id='app-root-state')
            if not script or not script.string:
                return dict(self._series_name_cache)

            state = self._decode_crex_app_root_state(script.string)
            if not state:
                return dict(self._series_name_cache)

            # Extract from fixture entries on the /series page (legacy + current SSR keys).
            for fixture_key in (
                'https://stats.crickapi.com/fixture/getFixture',
                'https://crickapi.com/fixture/getFixture',
            ):
                fixture_data = state.get(fixture_key)
                if isinstance(fixture_data, list):
                    self._update_series_cache_from_rows(fixture_data)
                elif isinstance(fixture_data, dict):
                    for fixtures in fixture_data.values():
                        if isinstance(fixtures, list):
                            self._update_series_cache_from_rows(fixtures)

            # Extract from any mapping block on the page (e.g. datewise / serieswise / homeSeries).
            self._update_series_cache_from_state(state)

            logger.info(f"Series name cache now holds {len(self._series_name_cache)} mappings (after /series harvest)")

        except Exception as e:
            logger.debug(f"Failed to fetch series names: {e}")

        return dict(self._series_name_cache)

    def _resolve_series_names_via_match_pages(self, missing_series_ids: List[str], matches: List[CREXMatch]) -> int:
        """Last-resort enrichment: fetch one match page per unmapped series_id.

        Each CREX match page embeds a `getHomeMapData*` block listing every series
        referenced on the page. One fetch per missing series_id therefore unlocks
        the name for every match in that series in a single round-trip.
        """
        if not missing_series_ids:
            return 0

        # Group matches by series_id so we can pick a representative URL per series
        # (cheap to skip series that suddenly appear in the cache mid-loop).
        by_series: Dict[str, List[CREXMatch]] = {}
        for m in matches:
            if m.series_id in missing_series_ids and m.match_url:
                by_series.setdefault(m.series_id, []).append(m)

        added = 0
        for sf in list(by_series.keys()):
            if sf in self._series_name_cache:
                continue
            url = by_series[sf][0].match_url
            try:
                html = self._fetch(url)
                if not html:
                    continue
                soup = BeautifulSoup(html, 'html.parser')
                script = soup.find('script', id='app-root-state')
                if not script or not script.string:
                    continue
                state = self._decode_crex_app_root_state(script.string)
                if not state:
                    continue
                added += self._update_series_cache_from_state(state)
            except Exception as e:
                logger.debug(f"Series-page fallback failed for {sf} via {url}: {e}")

        return added

    def _enrich_series_names(self, matches: List[CREXMatch]):
        """Fill in missing series names from CREX series directory."""
        # Always seed the cache with anything matches already carry (SSR / API rows).
        self._update_series_cache_from_rows([
            {'sf': m.series_id, 'n': m.series_name}
            for m in matches if m.series_id and m.series_name
        ])

        missing_count = sum(1 for m in matches if not m.series_name and m.series_id)
        if missing_count == 0:
            self._recheck_gender_from_series(matches)
            return

        logger.info(f"Enriching {missing_count} matches with missing series names")

        # First pass: cache + /series page mappings.
        series_map = self._fetch_series_name_map()

        def apply_map(source_label: str) -> int:
            applied = 0
            for match in matches:
                if not match.series_name and match.series_id:
                    name = self._series_name_cache.get(match.series_id) or series_map.get(match.series_id)
                    if name:
                        match.series_name = name
                        applied += 1
            if applied:
                logger.debug(f"Applied {applied} series names from {source_label}")
            return applied

        enriched = apply_map('cache + /series')

        # Second pass: any series_ids still missing get a one-off match-page fetch.
        still_missing = sorted({m.series_id for m in matches if not m.series_name and m.series_id})
        if still_missing:
            logger.info(
                f"{len(still_missing)} series IDs still unresolved after /series; "
                f"falling back to per-series match-page lookup: {still_missing}"
            )
            self._resolve_series_names_via_match_pages(still_missing, matches)
            enriched += apply_map('match-page fallback')

        logger.info(f"Enriched {enriched}/{missing_count} matches with series names")

        # Recheck gender now that series names are available
        self._recheck_gender_from_series(matches)

    def _recheck_gender_from_series(self, matches: List[CREXMatch]):
        """
        Recheck and correct gender classification after series names are enriched.
        
        This catches cases where the upstream g flag was wrong (e.g., g=1 for male)
        but the series name clearly indicates women's cricket (e.g., "Metrobank Women One Day Cup").
        """
        corrected = 0
        for match in matches:
            if match.gender == 'female':
                continue  # Already correctly identified as female
            
            # Build text to check for women's keywords
            text_to_check = f'{match.team1_name} {match.team2_name} {match.series_name}'
            inferred = self._detect_gender(text_to_check)
            
            if inferred == 'female' and match.gender != 'female':
                match.gender = 'female'
                corrected += 1
                logger.debug(f"Corrected gender to female for: {match.title} (series: {match.series_name})")
        
        if corrected > 0:
            logger.info(f"Corrected gender to female for {corrected} matches based on series/team names")
    
    def _filter_by_time_window(self, matches: List[CREXMatch], hours_ahead: int, hours_behind: int) -> List[CREXMatch]:
        """Filter matches by time window (similar to ESPN scraper approach)."""
        if not matches:
            return matches
        
        now = datetime.now(timezone.utc)
        earliest = now - timedelta(hours=hours_behind)
        latest = now + timedelta(hours=hours_ahead)
        
        filtered_matches = []
        
        for match in matches:
            # Skip matches without proper datetime
            if not match.date_time_gmt:
                logger.debug(f"Skipping match without datetime: {match.title}")
                continue
            
            try:
                # Parse ISO datetime
                dt = datetime.fromisoformat(match.date_time_gmt.replace('Z', '+00:00'))
                
                # Check if match is within time window
                if dt < earliest or dt > latest:
                    logger.debug(f"Skipping match outside time window: {match.title} at {match.date_time_gmt}")
                    continue
                
                filtered_matches.append(match)
                
            except ValueError:
                logger.debug(f"Skipping match with unparseable date: {match.title} - {match.date_time_gmt}")
                continue
        
        logger.info(f"Time filtered: {len(filtered_matches)}/{len(matches)} matches in window ({hours_behind}h behind to {hours_ahead}h ahead)")
        return filtered_matches

    def _rows_to_schedule_matches(
        self, rows: List[dict], formats: Optional[List[str]]
    ) -> List[CREXMatch]:
        """Convert raw CrickAPI/SSR fixture dicts to CREXMatch with optional format filter."""
        matches: List[CREXMatch] = []
        seen_links: set = set()
        for fx in rows:
            if not isinstance(fx, dict):
                continue
            m = self._fixture_row_to_schedule_match(fx)
            if not m:
                continue
            if m.match_url in seen_links:
                continue
            seen_links.add(m.match_url)
            if formats:
                model_fmt = format_type_to_model_format(m.format_type)
                if m.format_type not in formats and model_fmt not in formats:
                    continue
            matches.append(m)
        return matches
    
    def enhance_team_names_optimized(self, matches: List[CREXMatch]) -> List[CREXMatch]:
        """
        Optimized team name resolution with performance considerations.
        
        Uses cached comprehensive team data for fast resolution, with minimal
        tournament learning to avoid slowing down schedule requests.
        """
        if not matches:
            return matches
            
        try:
            from src.data.team_variant_resolver import CREXTeamVariantResolver
            from src.data.tournament_team_learner import TournamentTeamLearner
            
            resolver = CREXTeamVariantResolver()
            
            # Step 1: Fast batch resolve from comprehensive database (most teams covered)
            fkeys_to_lookup = []
            for match in matches:
                if match.team1_id and (not match.team1_name or match.team1_name == match.team1_id):
                    fkeys_to_lookup.append(match.team1_id)
                if match.team2_id and (not match.team2_name or match.team2_name == match.team2_id):
                    fkeys_to_lookup.append(match.team2_id)
            
            if fkeys_to_lookup:
                # Use mixed gender approach for better coverage
                resolved_variants = {}
                
                # Try both male and female variants for comprehensive coverage
                for gender in ['male', 'female']:
                    gender_variants = resolver.bulk_resolve_teams(fkeys_to_lookup, gender)
                    for fkey, variant in gender_variants.items():
                        if fkey not in resolved_variants:  # First match wins
                            resolved_variants[fkey] = variant
                
                # Apply resolved variants
                enhanced_count = 0
                for match in matches:
                    if match.team1_id in resolved_variants:
                        variant = resolved_variants[match.team1_id]
                        if not match.team1_name or match.team1_name == match.team1_id:
                            match.team1_name = variant.full_name
                            enhanced_count += 1
                    
                    if match.team2_id in resolved_variants:
                        variant = resolved_variants[match.team2_id]  
                        if not match.team2_name or match.team2_name == match.team2_id:
                            match.team2_name = variant.full_name
                            enhanced_count += 1
                
                logger.debug(f"Enhanced {enhanced_count} team names from comprehensive database")
            
            # Step 2: Limited tournament learning for truly new codes (performance optimized)
            unresolved = []
            for match in matches:
                if match.team1_name == match.team1_id:
                    unresolved.append(match.team1_id)
                if match.team2_name == match.team2_id:
                    unresolved.append(match.team2_id)
            
            # Only learn if we have few unresolved codes (avoid performance hit)
            if unresolved and len(unresolved) <= 5:  # Performance threshold
                learner = TournamentTeamLearner(max_learn_per_session=2)  # Reduced for performance
                learned_mappings = learner.learn_tournament_teams(unresolved, matches, self)
                
                # Apply learned names
                for match in matches:
                    if match.team1_id in learned_mappings:
                        match.team1_name = learned_mappings[match.team1_id]
                    if match.team2_id in learned_mappings:
                        match.team2_name = learned_mappings[match.team2_id]
            elif len(unresolved) > 5:
                logger.info(f"Skipping tournament learning for {len(unresolved)} codes (performance optimization)")
            
            # Update all match titles
            for match in matches:
                if match.team1_name and match.team2_name:
                    match.title = f"{match.team1_name} vs {match.team2_name}"
            
        except ImportError:
            logger.debug("Team learning system not available")  
        except Exception as e:
            logger.debug(f"Team learning enhancement failed: {e}")
            
        return matches
    
    def _parse_schedule_entry(self, link_element, href: str, date_str: str = None) -> Optional[CREXMatch]:
        """
        Parse a match entry from the schedule page.
        
        Args:
            link_element: BeautifulSoup element for the match link
            href: Link URL
            date_str: Date string from section header (e.g., "Sat, 24 Jan 2026")
            
        Returns:
            CREXMatch or None
        """
        try:
            # URL format: /scoreboard/{match_id}/{series_id}/{match_type}/{team1_id}/{team2_id}/{slug}/{page}
            # Example: /scoreboard/ZEE/2BL/4th-Match/2F/WP/bhu-w-vs-mas-w-4th-match-bhutan-womens-t20i-tri-series-2026/info
            # Note: split('/') gives ['', 'scoreboard', 'ZEE', ...]
            
            parts = href.strip('/').split('/')
            if len(parts) < 7:
                return None
            
            # Extract IDs from URL (after stripping leading slash)
            # parts = ['scoreboard', 'ZEE', '2BL', '4th-Match', '2F', 'WP', 'slug', 'info']
            match_id = parts[1] if len(parts) > 1 else ''
            series_id = parts[2] if len(parts) > 2 else ''
            match_type_raw = parts[3] if len(parts) > 3 else ''
            team1_id = parts[4] if len(parts) > 4 else ''
            team2_id = parts[5] if len(parts) > 5 else ''
            slug = parts[6] if len(parts) > 6 else ''
            
            # Clean up match type
            match_type = match_type_raw.replace('-', ' ').title()
            
            # Extract team names from the link content
            # Look for team name images or text
            team1_name = ''
            team2_name = ''
            
            # Try to find team images (they have alt text with team names)
            team_images = link_element.find_all('img', src=lambda x: x and 'Teams' in x)
            if len(team_images) >= 2:
                # First image is team1, last is team2
                team1_name = team_images[0].get('alt', '')
                team2_name = team_images[-1].get('alt', '')
            
            # Fallback: extract from slug
            if not team1_name or not team2_name:
                slug_match = re.match(r'([^-]+(?:-[^-]+)*)-vs-([^-]+(?:-[^-]+)*)', slug)
                if slug_match:
                    team1_name = slug_match.group(1).replace('-', ' ').title()
                    team2_name = slug_match.group(2).replace('-', ' ').title()
            
            # Get full text content for parsing additional info
            text = link_element.get_text(' ', strip=True)
            text_lower = text.lower()
            slug_lower = slug.lower()
            combined = text_lower + ' ' + slug_lower

            # Extract series name from slug (needed for series-level format fallback)
            series_name = ''
            series_match = re.search(r'(?:match|final|qualifier|eliminator|playoff)[-\s]+(.+?)(?:-\d{4})?$', slug.replace('-', ' '), re.I)
            if series_match:
                series_name = series_match.group(1).strip().title()
            else:
                slug_parts = slug.split('-vs-')
                if len(slug_parts) > 1:
                    after_teams = slug_parts[1]
                    series_name = re.sub(r'^[a-z-]+-(?:\d+(?:st|nd|rd|th)-)?match-', '', after_teams, flags=re.I)
                    series_name = series_name.replace('-', ' ').title()

            # Format: match-level (CREX explicit label) first, then series-level (known List A), then keyword/slug
            format_type = _parse_explicit_format(text)
            if format_type is None:
                series_lower = series_name.lower() if series_name else ''
                if any(k in series_lower or k in slug_lower for k in KNOWN_LIST_A_SERIES_STRINGS):
                    format_type = 'ODI'
            if format_type is None:
                if 'test' in combined and 'twenty' not in combined:
                    format_type = 'TEST'
                elif 'odi' in combined:
                    format_type = 'ODI'
                elif 't10' in combined or 't-10' in combined:
                    format_type = 'T10'
                elif '100' in combined or 'hundred' in combined or 'the hundred' in combined:
                    format_type = 'HUNDRED'
                elif 't20' in combined or 't20i' in combined:
                    format_type = 'T20'
            if format_type is None:
                format_type = 'T20'

            # Detect status from text
            status = 'upcoming'
            if 'live' in text_lower:
                status = 'live'
            elif 'won' in text_lower or 'lost' in text_lower:
                status = 'completed'
            
            # Extract time if shown (e.g., "3:30 PM")
            # CREX schedule times are in GMT (confirmed via supersmash.co.nz)
            time_match = re.search(r'(\d{1,2}:\d{2}\s*(?:AM|PM))', text, re.I)
            start_time = time_match.group(1) if time_match else None
            
            # Parse date and build GMT timestamp
            # Date shown is venue local date, time is GMT
            # For venues ahead of GMT (Asia/Pacific), GMT date may be previous day
            start_date = None
            date_time_gmt = None
            if date_str:
                # Parse the venue local date
                parsed_date, _, _ = self._parse_crex_datetime(date_str)
                start_date = parsed_date
                
                if start_time and parsed_date:
                    # Time is already GMT - just need to figure out the GMT date
                    # For venues ahead of GMT (NZ, AU, Asia), if GMT time is PM,
                    # the GMT date is typically the previous day
                    try:
                        time_obj = datetime.strptime(start_time.strip(), "%I:%M %p")
                        gmt_hour = time_obj.hour
                        gmt_minute = time_obj.minute
                        
                        # Parse venue date
                        venue_date = datetime.strptime(parsed_date, "%Y-%m-%d")
                        
                        # If GMT time is in the evening (after 7 PM UTC), the GMT date
                        # is likely the previous day for Asia-Pacific venues.
                        # Threshold is 19:00 UTC (not 18:00) because:
                        # - Pakistan midnight (PKT=UTC+5) = 19:00 UTC: matches at 18:xx UTC
                        #   are still same day in Pakistan, CREX shows same local date → no subtract
                        # - India midnight (IST=UTC+5:30) = 18:30 UTC: matches after 19:00 UTC
                        #   are next day in India → subtract correctly
                        # - Australia midnight (AEDT=UTC+11) = 13:00 UTC: any evening UTC match
                        #   is next day locally → caught by the >= 19 threshold
                        if gmt_hour >= 19:  # 7 PM or later in GMT
                            gmt_date = venue_date - timedelta(days=1)
                        else:
                            gmt_date = venue_date
                        
                        # Build the GMT timestamp
                        gmt_datetime = gmt_date.replace(hour=gmt_hour, minute=gmt_minute)
                        date_time_gmt = gmt_datetime.strftime("%Y-%m-%dT%H:%M:%SZ")
                        
                        # Also set start_date to GMT date for consistency
                        start_date = gmt_date.strftime("%Y-%m-%d")
                    except ValueError as e:
                        logger.debug(f"Failed to parse time '{start_time}': {e}")
            
            # Detect gender
            gender = self._detect_gender(text + team1_name + team2_name + slug)
            
            team1_name = normalize_crex_team_display_name(team1_name)
            team2_name = normalize_crex_team_display_name(team2_name)
            
            # Build match URL (always use /info page for details)
            match_url = urljoin(self.BASE_URL, href)
            if not match_url.endswith('/info'):
                match_url = re.sub(r'/(?:live|scorecard)$', '/info', match_url)
                if not match_url.endswith('/info'):
                    match_url = match_url.rstrip('/') + '/info'
            
            # Build title
            title = f"{team1_name} vs {team2_name}" if team1_name and team2_name else slug.replace('-', ' ').title()
            
            return CREXMatch(
                crex_id=match_id,
                series_id=series_id,
                slug=slug,
                title=title,
                team1_name=team1_name,
                team2_name=team2_name,
                team1_id=team1_id,
                team2_id=team2_id,
                match_type=match_type,
                series_name=series_name,
                format_type=format_type,
                status=status,
                start_date=start_date,
                start_time=start_time,
                date_time_gmt=date_time_gmt,
                match_url=match_url,
                gender=gender
            )
        
        except Exception as e:
            logger.debug(f"Failed to parse schedule entry: {e}")
            return None

    # =========================================================================
    # Match Details Parsing
    # =========================================================================
    
    def get_match_details(self, match_url: str) -> Optional[CREXMatch]:
        """
        Get full match details including venue and squads from match info page.
        
        Args:
            match_url: URL to match info page
            
        Returns:
            CREXMatch with full details or None
        """
        if 'cricket-live-score' in match_url:
            fetch_url = self._normalize_crex_live_score_url(match_url)
        else:
            fetch_url = match_url
            if not fetch_url.endswith('/info'):
                fetch_url = re.sub(r'/(?:live|scorecard)$', '/info', fetch_url)
                if not fetch_url.endswith('/info'):
                    fetch_url = fetch_url.rstrip('/') + '/info'
        
        html = self._fetch(fetch_url)
        if not html:
            return None
        
        soup = BeautifulSoup(html, 'html.parser')
        
        try:
            return self._parse_match_info_page(soup, fetch_url)
        except Exception as e:
            logger.error(f"Error parsing match info from {fetch_url}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _match_block_from_app_state(self, soup: BeautifulSoup, match_key: str) -> Optional[dict]:
        """Read ``match-{key}`` blob from script#app-root-state (cricket-live-score pages)."""
        if not match_key:
            return None
        script = soup.find('script', id='app-root-state')
        if not script or not script.string:
            return None
        state = self._decode_crex_app_root_state(script.string)
        if not state:
            return None
        blk = state.get(f'match-{match_key}')
        return blk if isinstance(blk, dict) else None

    def _parse_match_info_page(self, soup: BeautifulSoup, match_url: str) -> CREXMatch:
        """Parse match info page HTML."""
        
        # Extract IDs from URL
        # Legacy: scoreboard/ZEE/2BL/4th-Match/2F/WP/slug/info
        # Current: cricket-live-score/{slug}-{matchKey}
        url_path = match_url.replace('https://crex.com/', '').replace('http://crex.com/', '')
        parts = url_path.strip('/').split('/')
        
        match_id = ''
        series_id = ''
        match_type_raw = ''
        team1_id = ''
        team2_id = ''
        slug = ''
        live_blk: Optional[dict] = None
        
        if len(parts) >= 2 and parts[0] == 'cricket-live-score':
            slug_seg = parts[1].split('?')[0]
            slug = slug_seg
            tail_m = re.search(r'-([A-Za-z0-9]{2,10})$', slug_seg)
            if tail_m:
                match_id = tail_m.group(1)
            live_blk = self._match_block_from_app_state(soup, match_id)
            if live_blk:
                series_id = str(live_blk.get('sf') or '')
                t1 = live_blk.get('team1') or {}
                t2 = live_blk.get('team2') or {}
                if isinstance(t1, dict):
                    team1_id = str(t1.get('fkey') or '')
                if isinstance(t2, dict):
                    team2_id = str(t2.get('fkey') or '')
            match_type_raw = ''
        elif len(parts) > 1 and parts[0] == 'scoreboard':
            match_id = parts[1] if len(parts) > 1 else ''
            series_id = parts[2] if len(parts) > 2 else ''
            match_type_raw = parts[3] if len(parts) > 3 else ''
            team1_id = parts[4] if len(parts) > 4 else ''
            team2_id = parts[5] if len(parts) > 5 else ''
            slug = parts[6] if len(parts) > 6 else ''
        else:
            match_id = parts[-1] if parts else ''
        
        match_type = match_type_raw.replace('-', ' ').title() if match_type_raw else ''
        
        # Get page title/header for match info
        # Format: "BHU-W vs MAS-W, 4th T20, BHU-W Tri-Series 2026 info"
        title_element = soup.find('h1')
        title_text = title_element.get_text(strip=True) if title_element else ''
        
        # Parse title for teams and series
        title_match = re.match(r'(.+?)\s+vs\s+(.+?),\s*(.+?),\s*(.+?)\s*info', title_text, re.I)
        if title_match:
            team1_name = title_match.group(1).strip()
            team2_name = title_match.group(2).strip()
            match_type = title_match.group(3).strip()
            series_name = title_match.group(4).strip()
        else:
            # Fallback: try to extract from other elements
            team1_name = ''
            team2_name = ''
            series_name = ''
            
            # Look for team images (filter out generic placeholder alt text)
            team_images = soup.select('img[src*="Teams"]')
            if len(team_images) >= 2:
                alt1 = team_images[0].get('alt', '').strip()
                alt2 = team_images[1].get('alt', '').strip()
                generic_alts = {'team image', 'team important image', 'image', 'team', 'logo', ''}
                if alt1.lower() not in generic_alts:
                    team1_name = alt1
                if alt2.lower() not in generic_alts:
                    team2_name = alt2
        
        if live_blk:
            t1b = live_blk.get('team1') or {}
            t2b = live_blk.get('team2') or {}
            if isinstance(t1b, dict) and not team1_name:
                team1_name = (t1b.get('name') or '').strip()
            if isinstance(t2b, dict) and not team2_name:
                team2_name = (t2b.get('name') or '').strip()
            if not match_type:
                mn_lb = (live_blk.get('mn') or '').strip()
                if mn_lb:
                    match_type = f'{mn_lb} Match'
        
        # Try to find full team names in page content (for franchise teams)
        # CREX pages have full names like "Paarl Royals   Sunrisers Eastern Cape  Match info"
        page_text = soup.get_text()
        
        # Common franchise team name patterns (endings)
        team_patterns = [
            r'([\w\s]+(?:Royals|Cape|Sixers|Thunder|Stars|Warriors|Sunrisers|Strikers|Heat|Hurricanes|Renegades|Titans|Lions|Dolphins|Knights|Capitals|Kings|Challengers|Super Giants|Lucknow|Gujarat|Punjab|Rajasthan|Chennai|Mumbai|Kolkata|Delhi|Hyderabad|Bangalore))',
        ]
        
        # Look for pattern "Team1 vs Team2" or "Team1   Team2" with full names
        for pattern in team_patterns:
            vs_match = re.search(pattern + r'\s+(?:vs\.?|v)\s+' + pattern, page_text, re.I)
            if vs_match:
                team1_full = vs_match.group(1).strip()
                team2_full = vs_match.group(2).strip()
                # Only use if longer than current names (abbreviations are short)
                if len(team1_full) > len(team1_name):
                    logger.debug(f"Found full team name: {team1_name} -> {team1_full}")
                    team1_name = team1_full
                if len(team2_full) > len(team2_name):
                    logger.debug(f"Found full team name: {team2_name} -> {team2_full}")
                    team2_name = team2_full
                break
        
        # Also try extracting from the section right after the H1 title
        # Pattern: "...info Team1FullName   Team2FullName  Match info..."
        if len(team1_name) <= 5 or len(team2_name) <= 5:  # Still using abbreviations
            info_match = re.search(r'info\s+([\w\s]+?)\s{2,}([\w\s]+?)\s+Match info', page_text)
            if info_match:
                team1_candidate = info_match.group(1).strip()
                team2_candidate = info_match.group(2).strip()
                if len(team1_candidate) > 3 and len(team1_candidate) > len(team1_name):
                    team1_name = team1_candidate
                if len(team2_candidate) > 3 and len(team2_candidate) > len(team2_name):
                    team2_name = team2_candidate
                logger.debug(f"Extracted full names from header: {team1_name} vs {team2_name}")

        # Format: match-level (explicit in title/series link) first, then series-level (known List A)
        format_type = _parse_explicit_format(match_type) or _parse_explicit_format(title_text)
        if format_type is None:
            series_link = soup.find('a', href=re.compile(r'/series/'))
            if series_link:
                series_link_text = series_link.get_text(' ', strip=True)
                format_type = _parse_explicit_format(series_link_text)
        if format_type is None:
            series_lower = (series_name or '').lower()
            slug_lower = (slug or '').lower()
            if any(k in series_lower or k in slug_lower for k in KNOWN_LIST_A_SERIES_STRINGS):
                format_type = 'ODI'
        if format_type is None and 'odi' in match_type.lower():
            format_type = 'ODI'
        if format_type is None:
            format_type = 'T20'

        # Detect gender - include series name which often has explicit "Women" label
        gender = self._detect_gender(f'{title_text} {team1_name} {team2_name} {series_name}')
        
        # Parse date/time and venue
        # Look for text like "Saturday, 24 January, 10:00 AM" and venue below it
        date_str = None
        venue_name = None
        
        # Find the series info section - usually contains date and venue
        all_text = soup.get_text(' ', strip=True)
        
        # Date pattern: "Day, DD Month, HH:MM AM/PM" or "Day, DD Month"
        date_match = re.search(r'([A-Za-z]+day,\s*\d{1,2}\s+[A-Za-z]+(?:,\s*\d{1,2}:\d{2}\s*(?:AM|PM))?)', all_text, re.I)
        if date_match:
            date_str = date_match.group(1)
        
        # Parse date/time
        start_date, start_time, date_time_gmt = None, None, None
        if date_str:
            start_date, start_time, date_time_gmt = self._parse_crex_datetime(date_str)
        elif live_blk and isinstance(live_blk.get('t'), str):
            # Live routes often skip human-formatted date text, but include ISO timestamp in app state.
            try:
                dt_utc = datetime.fromisoformat(live_blk.get('t').replace('Z', '+00:00'))
                start_date = dt_utc.strftime('%Y-%m-%d')
                start_time = dt_utc.strftime('%I:%M %p').lstrip('0')
                date_time_gmt = dt_utc.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            except Exception:
                pass

        # PRIMARY: extract venue from text between datetime and "Team Form" / "Head to Head"
        # CREX page structure is always: [datetime] [venue name] Team Form (Last 5 matches)...
        # This approach is format-agnostic: no keyword list, handles commas, handles "Reserve" etc.
        if date_str:
            date_pos = all_text.find(date_str)
            if date_pos >= 0:
                after_date = all_text[date_pos + len(date_str):]
                boundary_match = re.search(r'(?:Team Form|Head to Head)', after_date, re.I)
                if boundary_match:
                    candidate = after_date[:boundary_match.start()].strip()
                    candidate = re.sub(r'\s+', ' ', candidate).strip()
                    # Strip trailing temperature artifacts (e.g., "26.1˚C", "23°C")
                    candidate = re.sub(r'\s*\d+(?:\.\d+)?[˚°]\s*C?$', '', candidate).strip()
                    # Strip trailing streaming/media partner names CREX appends to venue
                    # e.g., "Phillip Oval, Canberra, Australia FANCODE" → "Phillip Oval, Canberra, Australia"
                    candidate = re.sub(
                        r'(?:\s*,?\s*(?:FANCODE|Star\s+Sports?(?:\s+Network)?|JioHotstar|Hotstar|Disney\+?|'
                        r'Willow(?:\s+TV)?|Sky\s+Sports?|BT\s+Sport|DAZN|ESPN\+?|Fox\s+Sports?|'
                        r'SuperSport|Kayo|Channel\s+\d+|Ten\s+Sports?|PTV\s+Sports?|Geo\s+Super|'
                        r'Sony\s+(?:LIV|Six|Ten)|Cricbuzz|tapmad))+\s*$',
                        '',
                        candidate,
                        flags=re.I
                    ).strip().rstrip(',').strip()
                    if candidate and len(candidate) < 120:
                        venue_name = candidate
                        logger.info(f"Extracted venue from CREX page (between-sections): '{venue_name}'")

        # SECONDARY: regex-based fallback for pages with different structure
        # (e.g., no "Team Form" section, or venue appears before the datetime)
        if not venue_name:
            state_venue = (live_blk.get('v') or '').strip() if isinstance(live_blk, dict) else ''
            if state_venue:
                venue_name = state_venue

        if not venue_name:
            venue_patterns = [
                r'([A-Za-z\s\-\'\.]+(?:Stadium|Ground|Gardens|Oval|Arena|Park|Reserve|Centre|Center|Field|Academy|Club|Complex|International Cricket Ground)(?:,\s*[A-Za-z\s\-]+)?)\s*(?:Team Form|Head to Head|Match|\d+(?:\.\d+)?[˚°]|$)',
                r'(The\s+[A-Za-z\s\-\'\.]+,\s*[A-Za-z]+)\s*(?:Team Form|Head to Head|Match|\d+(?:\.\d+)?[˚°]|$)',
            ]
            for pattern in venue_patterns:
                venue_match = re.search(pattern, all_text)
                if venue_match:
                    venue_name = venue_match.group(1).strip()
                    venue_name = re.sub(r'\s+$', '', venue_name)
                    venue_name = self._clean_repeated_venue(venue_name)
                    break

        # TERTIARY: time → venue → temperature pattern
        # e.g., "8:00 AM Terdthai Cricket Ground, Bangkok 26.1˚C"
        if not venue_name and date_str:
            date_pos = all_text.find(date_str)
            if date_pos >= 0:
                after_date = all_text[date_pos:]
                fallback_match = re.search(
                    r'(?:AM|PM)\s+(.+?(?:Stadium|Ground|Gardens|Oval|Arena|Park|Reserve|Centre|Center|Field|Academy|Club|Complex)(?:,\s*[A-Za-z\s\-]+?)?)\s+(?:\d+(?:\.\d+)?[˚°]|\d+(?:\.\d+)?°C)',
                    after_date
                )
                if fallback_match:
                    venue_name = fallback_match.group(1).strip()
                    venue_name = self._clean_repeated_venue(venue_name)
                    logger.info(f"Extracted venue from CREX page (time-temp fallback): '{venue_name}'")
        
        # Create venue object
        venue = None
        if venue_name:
            city = self._extract_city_from_venue(venue_name)
            venue = CREXVenue(name=venue_name, city=city)
            logger.info(f"Extracted venue from CREX page: '{venue_name}'")
        else:
            # Log a snippet of text around where venue should be for debugging
            date_pos = all_text.find(date_str) if date_str else -1
            if date_pos >= 0:
                snippet = all_text[date_pos:date_pos+200]
                logger.warning(f"Could not extract venue from CREX page. Text near date: '{snippet[:150]}...'")
            else:
                logger.warning(f"Could not extract venue from CREX page (no date found either)")
        
        # Parse venue stats
        venue_stats = self._parse_venue_stats(soup)
        
        team1_name = normalize_crex_team_display_name(team1_name)
        team2_name = normalize_crex_team_display_name(team2_name)

        team1_name, team2_name, team1_id, team2_id = self._normalize_team_order(
            team1_name,
            team2_name,
            team1_id,
            team2_id,
            venue.name if venue else None,
            venue.city if venue else None,
        )

        # CREX squad tabs are JS-driven; use Playwright directly for squad extraction.
        logger.info("Fetching squads using Playwright-first path")
        team1, team2 = self.fetch_squads_with_playwright(
            match_url, team1_name, team2_name, team1_id, team2_id
        )
        if not ((team1 and team1.players) or (team2 and team2.players)):
            state_team1, state_team2 = self._extract_squads_from_embedded_state(
                soup=soup,
                team1_name=team1_name,
                team2_name=team2_name,
                team1_id=team1_id,
                team2_id=team2_id,
            )
            if state_team1 or state_team2:
                logger.info("Using embedded-state squad fallback for live page")
                team1 = state_team1 or team1
                team2 = state_team2 or team2

        # Final fallback: parse any visible HTML squad content if Playwright/state extraction
        # did not populate both teams. This preserves Playwright-first behavior while still
        # salvaging data when browser binaries are unavailable at runtime.
        if not (team1 and team1.players):
            html_team1 = self._parse_squad(soup, team1_id, team1_name, is_first_team=True)
            if html_team1 and html_team1.players:
                logger.info("Recovered team1 squad from static HTML fallback")
                team1 = html_team1
        if not (team2 and team2.players):
            html_team2 = self._parse_squad(soup, team2_id, team2_name, is_first_team=False)
            if html_team2 and html_team2.players:
                logger.info("Recovered team2 squad from static HTML fallback")
                team2 = html_team2
        
        has_squads = bool((team1 and team1.players) or (team2 and team2.players))
        
        # Build title
        title = f"{team1_name} vs {team2_name}" if team1_name and team2_name else slug.replace('-', ' ').title()
        
        # Create match object first so we can populate cache
        match = CREXMatch(
            crex_id=match_id,
            series_id=series_id,
            slug=slug,
            title=title,
            team1_name=team1_name,
            team2_name=team2_name,
            team1_id=team1_id,
            team2_id=team2_id,
            match_type=match_type,
            series_name=series_name,
            format_type=format_type,
            status='upcoming',
            start_date=start_date,
            start_time=start_time,
            date_time_gmt=date_time_gmt,
            match_url=match_url,
            venue=venue,
            venue_stats=venue_stats,
            gender=gender,
            team1=team1,
            team2=team2,
            has_squads=has_squads
        )
        
        # Note: Team variant population from match details is handled separately
        # via the comprehensive directory scraping rather than per-match learning
        
        return match
    
    def _parse_venue_stats(self, soup: BeautifulSoup) -> Optional[CREXVenueStats]:
        """Parse venue statistics from match info page."""
        try:
            stats = CREXVenueStats()
            
            text = soup.get_text(' ', strip=True)
            
            # Matches played
            matches_match = re.search(r'(\d+)\s*Matches', text)
            if matches_match:
                stats.matches_played = int(matches_match.group(1))
            
            # Win percentages
            bat_first_match = re.search(r'Win Bat first\s*(\d+)%', text)
            if bat_first_match:
                stats.win_bat_first_pct = float(bat_first_match.group(1))
            
            bowl_first_match = re.search(r'Win Bowl first\s*(\d+)%', text)
            if bowl_first_match:
                stats.win_bowl_first_pct = float(bowl_first_match.group(1))
            
            # Average innings scores
            avg_1st_match = re.search(r'Avg 1st Inns\s*(\d+)', text)
            if avg_1st_match:
                stats.avg_first_innings = float(avg_1st_match.group(1))
            
            avg_2nd_match = re.search(r'Avg 2(?:nd|st) Inns\s*(\d+)', text)
            if avg_2nd_match:
                stats.avg_second_innings = float(avg_2nd_match.group(1))
            
            # Pace vs Spin
            pace_match = re.search(r'Pace\s*(\d+)\s*Wkt\s*(\d+)%', text)
            if pace_match:
                stats.pace_wickets = int(pace_match.group(1))
                stats.pace_pct = float(pace_match.group(2))
            
            spin_match = re.search(r'Spin\s*(\d+)\s*Wkt', text)
            if spin_match:
                stats.spin_wickets = int(spin_match.group(1))
                stats.spin_pct = 100 - stats.pace_pct if stats.pace_pct else 0
            
            return stats if stats.matches_played > 0 else None
        
        except Exception as e:
            logger.debug(f"Failed to parse venue stats: {e}")
            return None
    
    def _parse_squad(self, soup: BeautifulSoup, team_id: str, team_name: str, is_first_team: bool) -> Optional[CREXTeam]:
        """
        Parse squad from match info page.
        
        NOTE: CREX uses JavaScript tabs to show squad data. The initial HTML only
        contains ONE team's squad (usually the second team in the URL). The other
        team's data is loaded via JavaScript when the tab is clicked.
        
        This method now:
        1. Extracts all players from the HTML
        2. Identifies which team they belong to from the tab structure
        3. Returns the full squad for the matching team, None for the other
        """
        try:
            players = []
            
            # Find all player links
            player_links = soup.select('a[href*="/player/"]')
            
            # Find which team's tab is active/visible
            # Look for pattern: "Squads SEC PR" where first abbreviation after "Squads" is active
            page_text = soup.get_text(' ', strip=True)
            squad_match = re.search(r'Squads?\s+([A-Z]{2,5})\s+([A-Z]{2,5})', page_text)
            
            active_team_abbr = None
            if squad_match:
                # The first abbreviation after "Squads" is the active/visible tab
                active_team_abbr = squad_match.group(1)
                logger.debug(f"Active squad tab: {active_team_abbr}")
            
            # Parse all players
            for link in player_links:
                href = link.get('href', '')
                
                # Extract player ID from URL: /player/quinton-de-kock-92 -> "92"
                player_match = re.search(r'/player/[^/]+-([A-Za-z0-9]+)$', href)
                if not player_match:
                    continue
                
                crex_player_id = player_match.group(1)
                
                # Get player name from link text or title
                name = link.get('title', '') or link.get_text(strip=True)
                
                # Clean up name - remove role text that got concatenated
                name = re.sub(r'(Batter|Bowler|All[- ]?Rounder|Wicket[- ]?[Kk]eeper|WK Batter|✈️|✈|\(C\)|\(WK\)|\(c\)|\(wk\))+', '', name, flags=re.IGNORECASE).strip()
                name = re.sub(r'\s+', ' ', name).strip()
                
                if not name:
                    # Extract from URL: quinton-de-kock -> Quinton De Kock
                    name_from_url = href.split('/')[-1].rsplit('-', 1)[0]
                    name = name_from_url.replace('-', ' ').title()
                
                # Get short name (shown on card)
                short_name = name.split()[0] if name else 'Unknown'
                
                # Look for role in parent element ONLY (not grandparent)
                # Grandparent contains all players' text and causes false matches
                parent = link.parent
                parent_text = parent.get_text(' ', strip=True) if parent else ''
                
                # Use only parent text for role detection
                context_text = parent_text
                
                # Detect role from the parent text (e.g., "Q d Kock (WK) Batter")
                role = 'Batter'  # Default
                if 'All Rounder' in context_text or 'All-Rounder' in context_text:
                    role = 'All Rounder'
                elif 'Bowler' in context_text:
                    role = 'Bowler'
                elif 'Batter' in context_text:
                    role = 'Batter'
                
                # Detect wicketkeeper from (WK) marker in THIS player's text
                is_wicketkeeper = '(WK)' in context_text
                if is_wicketkeeper:
                    role = 'WK'
                
                # Detect captain from (C) marker
                is_captain = '(C)' in context_text
                
                # Detect overseas (airplane emoji) in this player's text
                is_overseas = '✈️' in context_text or '✈' in context_text
                
                player = CREXPlayer(
                    crex_id=crex_player_id,
                    name=name,
                    short_name=short_name,
                    role=role,
                    is_captain=is_captain,
                    is_wicketkeeper=is_wicketkeeper,
                    is_overseas=is_overseas
                )
                
                # Avoid duplicates
                if not any(p.crex_id == player.crex_id for p in players):
                    players.append(player)
            
            logger.debug(f"Parsed {len(players)} players from HTML")
            
            # Determine if this team's data is in the HTML
            # The active tab abbreviation should match the team_id
            # team_id comes from the URL (e.g., "MY", "N0")
            
            # Check if this team's data is visible (active tab matches)
            is_visible_team = False
            abbreviation_found = False
            
            if active_team_abbr:
                abbreviation_found = True
                active_abbr_clean = active_team_abbr.replace('-W', '').replace('-M', '').upper()
                
                # Compare abbreviations (team_id might be e.g., "N0" for SEC)
                if team_id.upper() == active_abbr_clean:
                    is_visible_team = True
                
                # Also check if team_name abbreviation matches (first letters)
                team_abbr = ''.join([w[0] for w in team_name.split()]).upper()
                if team_abbr == active_abbr_clean:
                    is_visible_team = True
                
                # Also try common country/team abbreviations
                team_name_lower = team_name.lower().replace(' women', '').replace(' men', '')
                common_abbrs = {
                    'south africa': 'SA', 'west indies': 'WI', 'new zealand': 'NZ',
                    'sri lanka': 'SL', 'bangladesh': 'BAN', 'afghanistan': 'AFG',
                    'australia': 'AUS', 'england': 'ENG', 'india': 'IND',
                    'pakistan': 'PAK', 'zimbabwe': 'ZIM', 'ireland': 'IRE',
                    'scotland': 'SCO', 'netherlands': 'NED', 'malaysia': 'MAS',
                    'bhutan': 'BHU', 'nepal': 'NEP', 'oman': 'OMA', 'uae': 'UAE',
                    'usa': 'USA', 'canada': 'CAN', 'namibia': 'NAM', 'kenya': 'KEN',
                }
                for name_pattern, abbr in common_abbrs.items():
                    if name_pattern in team_name_lower:
                        if abbr == active_abbr_clean:
                            is_visible_team = True
                            logger.debug(f"Matched '{team_name}' to active tab '{active_team_abbr}' via common abbr '{abbr}'")
                        break
            
            # Only use fallback if we couldn't detect ANY active tab abbreviation
            # If we found an abbreviation but it doesn't match this team, 
            # this team's data is NOT visible (the other team's data is visible)
            if not abbreviation_found and not is_visible_team and players:
                is_visible_team = not is_first_team  # Default: second team is usually visible
            
            if is_visible_team and players:
                logger.info(f"CREX HTML contains {len(players)} players for {team_name}")
                return CREXTeam(
                    crex_id=team_id,
                    name=normalize_crex_team_display_name(team_name),
                    abbreviation=team_id,
                    players=players
                )
            else:
                logger.info(f"CREX HTML does not contain squad data for {team_name} (loaded via JavaScript)")
                return None
        
        except Exception as e:
            logger.debug(f"Failed to parse squad for {team_name}: {e}")
            return None

    def fetch_squads_with_playwright(self, match_url: str, team1_name: str, team2_name: str,
                                      team1_id: str, team2_id: str) -> Tuple[Optional[CREXTeam], Optional[CREXTeam]]:
        """
        Use Playwright to render the page and click both squad tabs to get all players.
        
        Uses the CREX page structure where:
        - Tab buttons have class 'playingxi-button' with team abbreviations (e.g., 'IRE', 'ITA')
        - The 'selected' class indicates the active tab
        - Player cards are in 'playingxi-card' sections
        
        This function extracts {tab_abbr: players} mapping and uses the abbreviation
        to match tabs to teams more accurately.
        
        Args:
            match_url: URL to the match info page
            team1_name: Name of team 1 from URL
            team2_name: Name of team 2 from URL
            team1_id: CREX ID of team 1
            team2_id: CREX ID of team 2
            
        Returns:
            Tuple of (team1, team2) CREXTeam objects with full squads.
        """
        try:
            from playwright.sync_api import sync_playwright
            
            logger.info(f"[PLAYWRIGHT] Fetching squads for {team1_name} vs {team2_name}")
            
            squads = {}  # {tab_abbr: players} mapping
            
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                
                # Navigate to match page (use domcontentloaded for faster loading)
                page.goto(match_url, wait_until='domcontentloaded', timeout=60000)
                # Wait for JavaScript to render
                page.wait_for_timeout(2000)
                
                # Scroll to load any lazy content
                page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
                page.wait_for_timeout(500)
                
                # Wait for squad section to load
                try:
                    page.wait_for_selector('a[href*="/player/"]', timeout=10000)
                except:
                    # New CREX live routes often expose squads under /match-details.
                    fallback_url = match_url.rstrip('/')
                    if not fallback_url.endswith('/match-details'):
                        fallback_url = f'{fallback_url}/match-details'
                    logger.info(f"[PLAYWRIGHT] Retrying squad extraction via {fallback_url}")
                    try:
                        page.goto(fallback_url, wait_until='domcontentloaded', timeout=60000)
                        page.wait_for_timeout(2000)
                        page.wait_for_selector('a[href*=\"/player/\"]', timeout=10000)
                    except:
                        logger.warning("[PLAYWRIGHT] No player links found on page")
                        browser.close()
                        return None, None
                
                # Find the squad tab buttons using the specific CREX class
                # CREX uses: <button class="playingxi-button selected"> IRE </button>
                tab_buttons = page.query_selector_all('button.playingxi-button')
                
                if not tab_buttons:
                    # Fallback: try generic button search
                    tab_buttons = page.query_selector_all('button')
                    tab_buttons = [btn for btn in tab_buttons if btn.is_visible() and 
                                   len(btn.inner_text().strip()) <= 10]
                
                squad_tabs = []
                for tab in tab_buttons:
                    text = tab.inner_text().strip()
                    if text and len(text) <= 10:
                        squad_tabs.append((tab, text))
                
                logger.info(f"[PLAYWRIGHT] Found {len(squad_tabs)} squad tabs: {[t[1] for t in squad_tabs]}")
                
                # Click each tab and extract players, keyed by tab abbreviation
                for tab, tab_abbr in squad_tabs:
                    try:
                        tab.click()
                        page.wait_for_timeout(800)  # Wait for tab content to load
                        
                        # Extract players from current view
                        players = self._extract_players_from_page(page)
                        if players:
                            squads[tab_abbr] = players
                            logger.info(f"[PLAYWRIGHT] Tab '{tab_abbr}': {len(players)} players extracted")
                        
                    except Exception as e:
                        logger.debug(f"[PLAYWRIGHT] Failed to process tab {tab_abbr}: {e}")
                
                browser.close()
            
            if not squads:
                logger.warning("[PLAYWRIGHT] No squads could be extracted from any tabs")
                return None, None
            
            # Now match tabs to teams using abbreviation matching
            # Build abbreviation-to-team mapping
            team1_abbrs = self._generate_team_abbreviations(team1_name, team1_id)
            team2_abbrs = self._generate_team_abbreviations(team2_name, team2_id)
            
            logger.info(f"[PLAYWRIGHT] Team1 '{team1_name}' abbrs: {team1_abbrs}")
            logger.info(f"[PLAYWRIGHT] Team2 '{team2_name}' abbrs: {team2_abbrs}")
            
            team1_players = None
            team2_players = None
            team1_tab = None
            team2_tab = None
            
            def _tab_matches_team(tab_abbr: str, team_abbrs: list, team_name: str) -> bool:
                """Check if a tab abbreviation matches a team using multiple strategies."""
                tab_upper = tab_abbr.upper().replace('-', '').replace(' ', '')
                
                # Strategy 1: Direct match after removing hyphens/spaces
                if any(abbr == tab_upper for abbr in team_abbrs):
                    return True
                
                # Strategy 2: Handle compound women's/A-team tab abbreviations
                # Tabs like 'PAKW-A', 'INDW-A', 'NEP-W', 'UAE-W', 'SA-W', 'OMN-W', 'QAT-W'
                # Strip common suffixes: -W (women), -A (A team), W-A (women A team)
                tab_parts = tab_abbr.upper().split('-')
                tab_base = tab_parts[0]  # e.g., 'PAKW' from 'PAKW-A', 'NEP' from 'NEP-W'
                
                # Further strip trailing 'W' from base (e.g., 'PAKW' -> 'PAK', 'INDW' -> 'IND')
                if tab_base.endswith('W') and len(tab_base) > 2:
                    tab_core = tab_base[:-1]  # 'PAKW' -> 'PAK'
                else:
                    tab_core = tab_base
                
                # Check if the core abbreviation matches any team abbreviation
                if any(abbr == tab_core for abbr in team_abbrs):
                    return True
                if any(abbr == tab_base for abbr in team_abbrs):
                    return True
                
                # Strategy 3: Check if team name contains the base country name
                # e.g., team_name "Pakistan A Women" should match tab "PAKW-A"
                # by checking if 'PAK' is a known abbreviation for the country in the team name
                COUNTRY_ABBR_MAP = {
                    'PAK': 'pakistan', 'IND': 'india', 'AUS': 'australia', 'ENG': 'england',
                    'NZ': 'new zealand', 'SA': 'south africa', 'WI': 'west indies',
                    'SL': 'sri lanka', 'BAN': 'bangladesh', 'AFG': 'afghanistan',
                    'ZIM': 'zimbabwe', 'IRE': 'ireland', 'SCO': 'scotland', 'NED': 'netherlands',
                    'UAE': 'united arab emirates', 'NAM': 'namibia', 'OMA': 'oman', 'OMN': 'oman',
                    'USA': 'united states', 'CAN': 'canada', 'NEP': 'nepal', 'QAT': 'qatar',
                    'BHR': 'bahrain', 'BRN': 'bahrain', 'KEN': 'kenya', 'UGA': 'uganda',
                    'PNG': 'papua new guinea', 'THA': 'thailand', 'MAS': 'malaysia',
                    'SIN': 'singapore', 'HK': 'hong kong', 'NOR': 'norway',
                }
                
                # Also build reverse map: country name -> list of abbreviations
                REVERSE_ABBR_MAP = {}
                for abbr, country in COUNTRY_ABBR_MAP.items():
                    REVERSE_ABBR_MAP.setdefault(country, []).append(abbr)
                
                team_name_lower = team_name.lower()
                # Strip qualifiers to get base country name (handles both full names and abbreviations)
                # Full names: "Pakistan A Women" -> "pakistan", "Nepal Women" -> "nepal"
                # Abbreviations: "NEP-W" -> "nep", "PAKW-A" -> "pakw" -> "pak"
                base_name = team_name_lower
                for suffix in [' a women', ' women', ' a ']:
                    base_name = base_name.replace(suffix, '').strip()
                # Also handle hyphenated abbreviation forms: NEP-W, PAKW-A, INDW-A
                base_name = re.sub(r'-w$', '', base_name, flags=re.I).strip()
                base_name = re.sub(r'-a$', '', base_name, flags=re.I).strip()
                # Strip trailing 'w' from merged abbreviations like 'pakw' -> 'pak'
                if len(base_name) <= 5 and base_name.endswith('w') and len(base_name) > 2:
                    base_name_core = base_name[:-1]
                else:
                    base_name_core = base_name
                
                for abbr_candidate in [tab_core, tab_base]:
                    if abbr_candidate in COUNTRY_ABBR_MAP:
                        country = COUNTRY_ABBR_MAP[abbr_candidate]
                        # Check full name match
                        if country in base_name or base_name in country:
                            return True
                        # Check if base_name is itself an abbreviation for this country
                        if base_name.upper() in REVERSE_ABBR_MAP.get(country, []):
                            return True
                        if base_name_core.upper() in REVERSE_ABBR_MAP.get(country, []):
                            return True
                
                # Strategy 4: Direct base comparison for abbreviated team names
                # When team name IS an abbreviation (e.g., "NEP-W"), compare bases directly
                # Tab "NEP-W" base = "NEP", Team "NEP-W" base after stripping = "NEP"
                team_base = team_name.upper().split('-')[0]
                if team_base.endswith('W') and len(team_base) > 2:
                    team_core = team_base[:-1]
                else:
                    team_core = team_base
                
                if tab_core == team_core and len(tab_core) >= 2:
                    return True
                if tab_base == team_base and len(tab_base) >= 2:
                    return True
                
                return False
            
            for tab_abbr, players in squads.items():
                # Check if this tab matches team1
                if _tab_matches_team(tab_abbr, team1_abbrs, team1_name):
                    team1_players = players
                    team1_tab = tab_abbr
                    logger.info(f"[PLAYWRIGHT] Tab '{tab_abbr}' matched to team1 '{team1_name}'")
                # Check if this tab matches team2
                elif _tab_matches_team(tab_abbr, team2_abbrs, team2_name):
                    team2_players = players
                    team2_tab = tab_abbr
                    logger.info(f"[PLAYWRIGHT] Tab '{tab_abbr}' matched to team2 '{team2_name}'")
            
            # If matching failed, fall back to remaining unmatched tabs
            # IMPORTANT: Don't reuse a tab that was already matched to another team!
            matched_tabs = set()
            if team1_tab:
                matched_tabs.add(team1_tab)
            if team2_tab:
                matched_tabs.add(team2_tab)
            
            # Get unmatched tabs in order
            unmatched_tabs = [(tab, players) for tab, players in squads.items() if tab not in matched_tabs]
            
            if team1_players is None and unmatched_tabs:
                team1_tab, team1_players = unmatched_tabs.pop(0)
                logger.warning(f"[PLAYWRIGHT] No match for team1, using unmatched tab '{team1_tab}'")
            if team2_players is None and unmatched_tabs:
                team2_tab, team2_players = unmatched_tabs.pop(0)
                logger.warning(f"[PLAYWRIGHT] No match for team2, using unmatched tab '{team2_tab}'")
            
            # Create team objects
            team1 = None
            team2 = None
            
            if team1_players:
                team1 = CREXTeam(
                    crex_id=team1_id,
                    name=team1_name,
                    abbreviation=team1_tab or team1_id,
                    players=team1_players
                )
                logger.info(f"[PLAYWRIGHT] Team1 '{team1_name}' (tab: {team1_tab}): {len(team1_players)} players")
            
            if team2_players:
                team2 = CREXTeam(
                    crex_id=team2_id,
                    name=team2_name,
                    abbreviation=team2_tab or team2_id,
                    players=team2_players
                )
                logger.info(f"[PLAYWRIGHT] Team2 '{team2_name}' (tab: {team2_tab}): {len(team2_players)} players")
            
            logger.info(f"[PLAYWRIGHT] NOTE: API layer will verify via player affiliations if needed.")
            
            return team1, team2
            
        except ImportError:
            logger.warning("[PLAYWRIGHT] Playwright not installed, cannot fetch squads via JavaScript rendering")
            return None, None
        except Exception as e:
            logger.error(f"[PLAYWRIGHT] Squad fetch failed: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def _generate_team_abbreviations(self, team_name: str, team_id: str) -> List[str]:
        """
        Generate possible abbreviations for a team name.
        
        Args:
            team_name: Full team name (e.g., "Ireland", "Perth Scorchers")
            team_id: CREX team ID
            
        Returns:
            List of possible abbreviations in uppercase
        """
        abbrs = set()
        
        # Add the team ID
        abbrs.add(team_id.upper().replace('-', ''))
        
        # Standard country/team abbreviations
        KNOWN_ABBRS = {
            'ireland': ['IRE', 'IRL'],
            'italy': ['ITA', 'ITALY'],
            'australia': ['AUS'],
            'india': ['IND'],
            'england': ['ENG'],
            'pakistan': ['PAK'],
            'new zealand': ['NZ', 'NZL'],
            'south africa': ['SA', 'RSA', 'SAF'],
            'west indies': ['WI', 'WIN'],
            'sri lanka': ['SL', 'SRI'],
            'bangladesh': ['BAN', 'BD'],
            'afghanistan': ['AFG'],
            'zimbabwe': ['ZIM'],
            'scotland': ['SCO'],
            'netherlands': ['NED', 'NL'],
            'nepal': ['NEP'],
            'oman': ['OMA', 'OMN'],
            'uae': ['UAE'],
            'usa': ['USA'],
            'united states': ['USA', 'US'],
            'united states of america': ['USA', 'US'],
            'canada': ['CAN'],
            'hong kong': ['HK', 'HKG'],
            'malaysia': ['MAS', 'MAL', 'MYS'],
            'bhutan': ['BHU'],
            'qatar': ['QAT'],
            'bahrain': ['BHR', 'BAH'],
            'kuwait': ['KUW', 'KWT'],
            'saudi arabia': ['SAU', 'KSA'],
            'united arab emirates': ['UAE'],
            'namibia': ['NAM'],
            'uganda': ['UGA'],
            'kenya': ['KEN'],
            'papua new guinea': ['PNG'],
            'thailand': ['THA'],
            'singapore': ['SIN', 'SGP'],
            'germany': ['GER'],
            'bermuda': ['BER'],
            'cayman islands': ['CAY'],
            'nigeria': ['NIG'],
            'botswana': ['BOT'],
            'cameroon': ['CMR'],
            'romania': ['ROM'],
            'argentina': ['ARG'],
            'brazil': ['BRA'],
            'vanuatu': ['VAN'],
            'fiji': ['FIJ'],
            'samoa': ['SAM'],
            'cambodia': ['KHM', 'CAM'],
            'perth scorchers': ['PRS', 'PS', 'PERTH'],
            'sydney sixers': ['SYS', 'SS', 'SIXERS'],
            'sydney thunder': ['SYT', 'ST', 'THUNDER'],
            'melbourne stars': ['MLS', 'STARS'],
            'melbourne renegades': ['MLR', 'RENEGADES'],
            'brisbane heat': ['BRH', 'HEAT'],
            'hobart hurricanes': ['HOB', 'HURRICANES'],
            'adelaide strikers': ['ADS', 'STRIKERS'],
            'northern brave': ['NB', 'NBW', 'BRAVE'],
            'canterbury': ['CTB', 'CMW', 'CANTERBURY'],  # Note: NOT 'CAN' - that's Canada
            'auckland': ['AKL', 'AHW', 'AUCKLAND'],  # AHW = Auckland Hearts Women
            'wellington': ['WEL', 'WBW', 'WELLINGTON'],  # WBW = Wellington Blaze Women
            'otago': ['OTA', 'OSW', 'OTAGO'],  # OSW = Otago Sparks Women
            'central stags': ['CS', 'STAGS'],
            'central districts': ['CD', 'CHW', 'CENTRAL'],  # CHW = Central Hinds Women
            # NZ Women's Super Smash franchise names
            'auckland hearts': ['AHW', 'AH', 'HEARTS'],
            'northern brave women': ['NBW', 'NB', 'BRAVE'],
            'wellington blaze': ['WBW', 'WB', 'BLAZE'],
            'canterbury magicians': ['CMW', 'CM', 'MAGICIANS'],
            'central hinds': ['CHW', 'CH', 'HINDS'],
            'otago sparks': ['OSW', 'OS', 'SPARKS'],
        }
        
        # Check known abbreviations
        # Strip ' women', ' a women', ' a', '-w', '-a' to get base country/team name
        name_lower = team_name.lower().replace(' a women', '').replace(' women', '').replace('-w', '').replace('-a', '').strip()
        # Also strip trailing ' a' for A-teams (e.g., "pakistan a" -> "pakistan")
        if name_lower.endswith(' a'):
            name_lower = name_lower[:-2].strip()
        # Strip trailing 'w' from merged abbreviations like 'pakw' -> 'pak' (only for short names)
        if len(name_lower) <= 5 and name_lower.endswith('w') and len(name_lower) > 2:
            name_lower_core = name_lower[:-1]
        else:
            name_lower_core = name_lower
        
        # Direct lookup: name_lower is a full country name (e.g., 'nepal', 'pakistan')
        if name_lower in KNOWN_ABBRS:
            abbrs.update(KNOWN_ABBRS[name_lower])
        elif name_lower_core in KNOWN_ABBRS:
            abbrs.update(KNOWN_ABBRS[name_lower_core])
        else:
            # Reverse lookup: name_lower might itself BE an abbreviation (e.g., 'nep', 'pak')
            # This happens when CREX uses abbreviated team names like 'NEP-W', 'PAKW-A'
            for country_name, country_abbrs in KNOWN_ABBRS.items():
                if name_lower.upper() in country_abbrs or name_lower_core.upper() in country_abbrs:
                    abbrs.update(country_abbrs)
                    name_lower = country_name  # Use the full country name for further processing
                    break
        
        # For women's teams, also generate compound abbreviations that CREX uses
        # e.g., "Nepal Women" -> add 'NEPW', "Pakistan A Women" -> add 'PAKW', 'PAKWA'
        is_womens = 'women' in team_name.lower() or '-w' in team_name.lower()
        is_a_team = ' a ' in team_name.lower() or team_name.lower().endswith(' a') or '-a' in team_name.lower()
        if is_womens and name_lower in KNOWN_ABBRS:
            for base_abbr in KNOWN_ABBRS[name_lower]:
                abbrs.add(base_abbr + 'W')  # e.g., NEPW, PAKW, INDW, UAEW
                if is_a_team:
                    abbrs.add(base_abbr + 'WA')  # e.g., PAKWA, INDWA
        
        # Also check partial matches for franchise teams (e.g., "Auckland Women" should match "auckland")
        # BUT: Skip partial matching for short names (<=4 chars) to avoid false positives
        # e.g., "CAN" is a substring of both "canada" and "canterbury" - we don't want to match both!
        if len(name_lower) > 4:
            for known_name, known_abbrs in KNOWN_ABBRS.items():
                # Only match if the known_name is contained in our team name (not vice versa)
                # This allows "Auckland Hearts" to match "auckland", but prevents
                # "can" from matching "canterbury"
                if known_name in name_lower:
                    abbrs.update(known_abbrs)
        
        # Reserved country abbreviations - never auto-generate these for non-country teams
        # These are used by international teams and should not collide with domestic teams
        RESERVED_COUNTRY_ABBRS = {
            'AUS', 'IND', 'ENG', 'PAK', 'NZ', 'SA', 'WI', 'SL', 'BAN', 'AFG',
            'ZIM', 'IRE', 'SCO', 'NED', 'UAE', 'NAM', 'OMA', 'USA', 'CAN', 'KEN',
            'NEP', 'PNG', 'HK', 'MAS', 'SIN', 'BHU', 'MYA', 'JPN', 'KOR', 'THA',
            'UGA', 'TAN', 'RWA', 'NIG', 'BOT', 'GHA', 'GER', 'ITA', 'FRA', 'BER',
        }
        
        # Check if this team name is a country (if so, it can use reserved abbrs)
        # After reverse lookup above, name_lower is the full country name if it was resolved
        is_country_team = (name_lower in KNOWN_ABBRS and any(
            abbr in RESERVED_COUNTRY_ABBRS for abbr in KNOWN_ABBRS.get(name_lower, [])
        )) or any(abbr in RESERVED_COUNTRY_ABBRS for abbr in abbrs)
        
        # Generate from first letters of words
        words = team_name.replace('-', ' ').split()
        if words:
            # First 3 letters of first word
            auto_abbr_3 = words[0][:3].upper()
            if is_country_team or auto_abbr_3 not in RESERVED_COUNTRY_ABBRS:
                abbrs.add(auto_abbr_3)
            
            # First letter of each word
            abbrs.add(''.join(w[0] for w in words if w).upper())
            
            # First 2-3 letters
            if len(words[0]) >= 2:
                auto_abbr_2 = words[0][:2].upper()
                if is_country_team or auto_abbr_2 not in RESERVED_COUNTRY_ABBRS:
                    abbrs.add(auto_abbr_2)
        
        return list(abbrs)
    
    def _extract_players_from_page(self, page) -> List[CREXPlayer]:
        """Extract player data from current Playwright page state."""
        players = []
        
        # Find all player links
        player_links = page.query_selector_all('a[href*="/player/"]')
        
        for link in player_links:
            try:
                href = link.get_attribute('href') or ''
                
                # Extract player ID from URL
                player_match = re.search(r'/player/[^/]+-([A-Za-z0-9]+)$', href)
                if not player_match:
                    continue
                
                crex_player_id = player_match.group(1)
                
                # Get parent element text for role detection
                parent = link.evaluate('el => el.parentElement ? el.parentElement.innerText : ""')
                
                # Get player name (clean it)
                name_raw = link.inner_text().strip()
                # Strip newlines, tabs, and role labels that Playwright may include
                name_clean = re.sub(r'[\n\r\t]+', ' ', name_raw)
                name = re.sub(r'(Batter|Bowler|All[- ]?Rounder|Wicket[- ]?keeper|Wicket[- ]?Keeper|WK Batter|✈️|✈|\(C\)|\(WK\)|\(c\)|\(wk\))+', '', name_clean, flags=re.IGNORECASE).strip()
                # Collapse multiple spaces
                name = re.sub(r'\s+', ' ', name).strip()
                
                if not name:
                    name_from_url = href.split('/')[-1].rsplit('-', 1)[0]
                    name = name_from_url.replace('-', ' ').title()
                
                short_name = name.split()[0] if name else 'Unknown'
                
                # Detect role
                context_text = parent or name_raw
                role = 'Batter'
                if 'All Rounder' in context_text or 'All-Rounder' in context_text:
                    role = 'All Rounder'
                elif 'Bowler' in context_text:
                    role = 'Bowler'
                elif 'Batter' in context_text:
                    role = 'Batter'
                
                is_wicketkeeper = '(WK)' in context_text
                if is_wicketkeeper:
                    role = 'WK'
                
                is_captain = '(C)' in context_text
                is_overseas = '✈️' in context_text or '✈' in context_text
                
                player = CREXPlayer(
                    crex_id=crex_player_id,
                    name=name,
                    short_name=short_name,
                    role=role,
                    is_captain=is_captain,
                    is_wicketkeeper=is_wicketkeeper,
                    is_overseas=is_overseas
                )
                
                # Avoid duplicates
                if not any(p.crex_id == player.crex_id for p in players):
                    players.append(player)
                    
            except Exception as e:
                logger.debug(f"Failed to extract player: {e}")
                continue
        
        return players

    # =========================================================================
    # Live Match / Toss Parsing
    # =========================================================================
    
    def get_live_match(self, match_url: str) -> Optional[CREXMatch]:
        """
        Get live match details including toss and playing XI.
        
        Args:
            match_url: URL to match page (will convert to /live)
            
        Returns:
            CREXMatch with toss/playing XI info or None
        """
        # cricket-live-score uses a single page; /live and /info are not valid paths.
        if 'cricket-live-score' in match_url:
            live_url = self._normalize_crex_live_score_url(match_url)
        else:
            live_url = re.sub(r'/(?:info|scorecard)$', '/live', match_url)
            if not live_url.endswith('/live'):
                live_url = live_url.rstrip('/') + '/live'
        
        html = self._fetch(live_url, timeout=20)
        if not html:
            return None
        
        soup = BeautifulSoup(html, 'html.parser')
        
        try:
            # First get basic match info
            match = self.get_match_details(match_url)
            if not match:
                return None
            
            # Parse toss info
            toss_winner, toss_decision = self._parse_toss(soup)
            if toss_winner:
                match.toss_winner = toss_winner
                match.toss_decision = toss_decision
                match.status = 'live'
            
            # Parse playing XI if available
            playing_xi = self._parse_playing_xi(soup)
            if playing_xi:
                match.playing_xi_available = True
            
            return match
        
        except Exception as e:
            logger.error(f"Error parsing live match from {live_url}: {e}")
            return None
    
    def _parse_toss(self, soup: BeautifulSoup) -> Tuple[Optional[str], Optional[str]]:
        """
        Parse toss result from live page.
        
        Looks for text like "IND opt to bowl" or "NZ won the toss and elected to bat"
        
        Returns:
            (toss_winner, toss_decision) or (None, None)
        """
        try:
            text = soup.get_text(' ', strip=True)
            
            # Pattern 1: "TEAM opt to bat/bowl"
            opt_match = re.search(r'([A-Z]{2,4}(?:-W)?)\s+opt\s+to\s+(bat|bowl|field)', text, re.I)
            if opt_match:
                winner = opt_match.group(1)
                decision = opt_match.group(2).lower()
                if decision == 'field':
                    decision = 'bowl'
                return winner, decision
            
            # Pattern 2: "TEAM won the toss and elected to bat/bowl"
            toss_match = re.search(r'([A-Za-z\s]+)\s+won\s+the\s+toss\s+and\s+(?:elected|opted|chose)\s+to\s+(bat|bowl|field)', text, re.I)
            if toss_match:
                winner = toss_match.group(1).strip()
                decision = toss_match.group(2).lower()
                if decision == 'field':
                    decision = 'bowl'
                return winner, decision
            
            return None, None
        
        except Exception as e:
            logger.debug(f"Failed to parse toss: {e}")
            return None, None
    
    def _parse_playing_xi(self, soup: BeautifulSoup) -> Optional[Dict[str, List[CREXPlayer]]]:
        """
        Parse playing XI from live page.
        
        Returns:
            Dict with 'team1' and 'team2' lists of players, or None
        """
        try:
            # Look for "Playing XI" section
            text = soup.get_text(' ', strip=True)
            
            # Check if playing XI is mentioned
            if 'Playing XI' not in text and 'playing xi' not in text.lower():
                return None
            
            # For now, return indication that XI is available
            # Full parsing would require identifying the specific structure
            return {'available': True}
        
        except Exception as e:
            logger.debug(f"Failed to parse playing XI: {e}")
            return None

    # =========================================================================
    # Database Matching Methods
    # =========================================================================
    
    def get_player_team_affiliation(self, player_db_id: int, format_type: str = 'T20', 
                                     gender: str = 'male') -> Optional[Dict]:
        """
        Query which team a player most recently played for in the database.
        
        This is used to verify team assignments from CREX scraping. After matching
        players to the database, we can determine the actual team identity by
        checking which team the majority of players are affiliated with.
        
        Args:
            player_db_id: Database player ID
            format_type: 'T20' or 'ODI'
            gender: 'male' or 'female'
            
        Returns:
            Dict with team_id, team_name, match_count or None if not found
        """
        if not player_db_id:
            return None
        
        try:
            with get_db_connection() as conn:
                cursor = conn.cursor()
                # Query match_players + matches to find most recent team_id for this player
                # We look at the most recent matches to determine current affiliation
                cursor.execute("""
                    SELECT pms.team_id, t.name as team_name, COUNT(*) as match_count,
                           MAX(m.date) as last_match_date
                    FROM player_match_stats pms
                    JOIN matches m ON m.match_id = pms.match_id
                    JOIN teams t ON t.team_id = pms.team_id
                    WHERE pms.player_id = ? 
                      AND m.match_type = ? 
                      AND m.gender = ?
                    GROUP BY pms.team_id
                    ORDER BY MAX(m.date) DESC, match_count DESC
                    LIMIT 1
                """, (player_db_id, format_type, gender))
                
                result = cursor.fetchone()
            
            if result:
                return {
                    'team_id': result['team_id'],
                    'team_name': result['team_name'],
                    'match_count': result['match_count'],
                    'last_match_date': result['last_match_date']
                }
            return None
            
        except Exception as e:
            logger.error(f"Error getting player team affiliation for player_id={player_db_id}: {e}")
            return None
    
    def get_squad_team_affiliations(self, players: List[CREXPlayer], format_type: str = 'T20',
                                     gender: str = 'male') -> Dict[int, int]:
        """
        For a list of players, determine how many belong to each team.
        
        This is the core logic for affirmative team assignment. After scraping
        players and matching them to DB IDs, we count which database team each
        player belongs to. The team with the majority of players is the actual team.
        
        Args:
            players: List of CREXPlayer objects with db_player_id populated
            format_type: 'T20' or 'ODI'
            gender: 'male' or 'female'
            
        Returns:
            Dict mapping team_id -> count of players affiliated with that team
        """
        affiliations = {}  # team_id -> count
        
        for player in players:
            if not player.db_player_id:
                continue
                
            affiliation = self.get_player_team_affiliation(
                player.db_player_id, format_type, gender
            )
            
            if affiliation:
                team_id = affiliation['team_id']
                affiliations[team_id] = affiliations.get(team_id, 0) + 1
        
        return affiliations
    
    def determine_team_from_players(self, players: List[CREXPlayer], format_type: str = 'T20',
                                     gender: str = 'male') -> Optional[Dict]:
        """
        Determine which team a squad belongs to based on player affiliations.
        
        This is the authoritative team assignment function. It looks at all matched
        players and returns the team that the majority of them belong to.
        
        Args:
            players: List of CREXPlayer objects with db_player_id populated
            format_type: 'T20' or 'ODI'
            gender: 'male' or 'female'
            
        Returns:
            Dict with team_id, team_name, player_count, total_matched, confidence
            or None if no affiliation could be determined
        """
        if not players:
            return None
        
        affiliations = self.get_squad_team_affiliations(players, format_type, gender)
        
        if not affiliations:
            return None
        
        # Find the team with the most players
        best_team_id = max(affiliations, key=affiliations.get)
        best_count = affiliations[best_team_id]
        total_matched = sum(affiliations.values())
        
        # Get team name
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM teams WHERE team_id = ?", (best_team_id,))
            result = cursor.fetchone()
        
        team_name = result['name'] if result else f"Team {best_team_id}"
        
        # Calculate confidence (proportion of matched players from this team)
        confidence = best_count / total_matched if total_matched > 0 else 0
        
        return {
            'team_id': best_team_id,
            'team_name': team_name,
            'player_count': best_count,
            'total_matched': total_matched,
            'confidence': confidence,
            'all_affiliations': affiliations  # For debugging mixed squads
        }
    
    def match_venue_to_db(
        self, venue: CREXVenue, gender: str = 'male', format_type: str = 'T20'
    ) -> Optional[Tuple[int, str]]:
        """
        Match CREX venue to database venue.
        
        Args:
            venue: CREX venue data
            gender: 'male' or 'female' for venue filtering
            format_type: 'T20' or 'ODI' - include venues with matches in this format
            
        Returns:
            (venue_id, venue_name) or None
        """
        if not venue:
            return None
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Get venues with enough matches (T20 or ODI), ordered by match count
            cursor.execute("""
                SELECT v.venue_id, v.name, v.city, v.country, COUNT(*) as match_count
                FROM venues v
                JOIN matches m ON m.venue_id = v.venue_id
                WHERE m.match_type IN ('T20', 'ODI') AND m.gender = ?
                GROUP BY v.venue_id
                HAVING COUNT(*) >= 3
                ORDER BY match_count DESC
            """, (gender,))
            
            db_venues = cursor.fetchall()
            
            # Clean venue name - strip common sponsor prefixes and suffixes
            def local_normalize_venue_name(name: str) -> str:
                if not name:
                    return ""
                # Strip common sponsor/naming prefixes (2-3 letter codes often sponsors)
                # E.g., "AM Gelephu" -> "Gelephu", "JW Marriott Stadium" -> "Marriott Stadium"
                cleaned = re.sub(r'^[A-Z]{1,3}\s+', '', name.strip())
                # Also strip "The " prefix
                cleaned = re.sub(r'^The\s+', '', cleaned, flags=re.I)
                # Remove trailing notes like "Team Form" or "YouTube" that CREX sometimes includes
                cleaned = re.sub(r'\s+Team Form$', '', cleaned, flags=re.I)
                cleaned = re.sub(r'\s+YouTube$', '', cleaned, flags=re.I)
                cleaned = re.sub(r'\s+Hotstar$', '', cleaned, flags=re.I)
                cleaned = re.sub(r'\s+Live$', '', cleaned, flags=re.I)
                return cleaned
            
            venue_name_clean = local_normalize_venue_name(venue.name)
            
            # Try canonical alias lookup first (e.g., "Optus Stadium" -> "Perth Stadium")
            canonical_name = get_canonical_venue_name(venue.name)
            canonical_clean = get_canonical_venue_name(venue_name_clean)
            
            # Create list of names to try matching
            names_to_try = [venue.name]
            if venue_name_clean != venue.name:
                names_to_try.append(venue_name_clean)
            if canonical_name != venue.name:
                names_to_try.append(canonical_name)
            if canonical_clean != venue_name_clean and canonical_clean not in names_to_try:
                names_to_try.append(canonical_clean)
            
            best_match = None
            best_score = 0.0
            
            for try_name in names_to_try:
                for row in db_venues:
                    db_name = row['name']
                    db_name_clean = local_normalize_venue_name(db_name)
                    
                    # Try both original and cleaned names
                    score1 = venue_similarity(try_name, db_name)
                    score2 = venue_similarity(try_name, db_name_clean)
                    # Also try matching against the database name's canonical form
                    db_canonical = get_canonical_venue_name(db_name)
                    score3 = venue_similarity(try_name, db_canonical) if db_canonical != db_name else 0
                    score = max(score1, score2, score3)
                    
                    # Boost score if city matches
                    if venue.city and row['city']:
                        if venue.city.lower() in row['city'].lower():
                            score += 0.1
                    
                    if score > best_score:
                        best_score = score
                        best_match = (row['venue_id'], row['name'])
            
            if best_match and best_score >= 0.7:
                logger.info(f"Matched venue '{venue.name}' to '{best_match[1]}' (score: {best_score:.2f})")
                return best_match
            
            # Fallback: match against all venues (including those with 0 matches, e.g. Uplands College)
            cursor.execute("""
                SELECT venue_id, name, city, country FROM venues
                WHERE country IS NOT NULL
                ORDER BY name
            """)
            all_venues = cursor.fetchall()
        
        for try_name in names_to_try:
            for row in all_venues:
                if row['venue_id'] in {r['venue_id'] for r in db_venues}:
                    continue  # Already checked above
                db_name = row['name']
                db_name_clean = local_normalize_venue_name(db_name)
                score1 = venue_similarity(try_name, db_name)
                score2 = venue_similarity(try_name, db_name_clean)
                db_canonical = get_canonical_venue_name(db_name)
                score3 = venue_similarity(try_name, db_canonical) if db_canonical != db_name else 0
                score = max(score1, score2, score3)
                if venue.city and row['city'] and venue.city.lower() in (row['city'] or '').lower():
                    score += 0.1
                if score > best_score:
                    best_score = score
                    best_match = (row['venue_id'], row['name'])
        
        if best_match and best_score >= 0.7:
            logger.info(f"Matched venue '{venue.name}' to '{best_match[1]}' (score: {best_score:.2f}, fallback)")
            return best_match
        
        logger.warning(f"No database match for venue: {venue.name}")
        return None
    
    def _prune_conflicting_crex_alias_expansions(self, team: CREXTeam, names: List[str]) -> List[str]:
        """
        Drop abbreviation-table expansions that contradict the scraped full name.

        CREX uses ``MS`` for **Multan Sultans**, but our BBL table maps ``ms`` → Melbourne
        Stars. That added alias used to win an early exact match depending on SQL row order.
        Similarly ``st`` → Sydney Thunder can clash with unrelated "Stars"/"Strikers" sides.
        """
        primary = (team.name or '').lower()
        out: List[str] = []
        seen: set = set()
        for n in names:
            if not n or not str(n).strip():
                continue
            key = n.strip().lower()
            if key in seen:
                continue
            if key in ('melbourne stars', 'melbourne stars women'):
                if 'multan' in primary:
                    continue
            if key in ('multan sultans', 'multan sultans women'):
                if 'melbourne' in primary and 'multan' not in primary:
                    continue
            if key in ('sydney thunder', 'sydney thunder women'):
                if ('stars' in primary or 'striker' in primary) and 'sydney' not in primary:
                    continue
            seen.add(key)
            out.append(n)
        return out

    def match_team_to_db(self, team: CREXTeam, gender: str = 'male') -> Optional[Tuple[int, str]]:
        """
        Match CREX team to database team.
        
        Uses a two-pass approach:
        1. First searches teams with T20 match history (preferred -- confirms real participant)
        2. Falls back to ALL teams in the database (catches manually-inserted teams like Afghanistan)
        
        Args:
            team: CREX team data
            gender: 'male' or 'female' for team filtering
            
        Returns:
            (team_id, team_name) or None
        """
        if not team:
            return None
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Pass 1: Teams with T20 match history (most reliable)
            cursor.execute("""
                SELECT DISTINCT t.team_id, t.name
                FROM teams t
                JOIN matches m ON t.team_id IN (m.team1_id, m.team2_id)
                WHERE m.match_type = 'T20' AND m.gender = ?
            """, (gender,))
            
            db_teams = cursor.fetchall()
        
        team_names = [team.name, team.abbreviation]
        
        # Team rebrandings / naming variants (new display name -> DB canonical name).
        # Includes both men's and women's franchise names.
        team_rebrand_aliases = {
            # Men's
            'northern brave': 'northern districts',
            'southern brave': 'southern districts', 
            'central stags': 'central districts',
            'otago volts': 'otago',
            'auckland aces': 'auckland',
            'wellington firebirds': 'wellington',
            'canterbury kings': 'canterbury',
            # Women's Super Smash franchise names
            'auckland hearts': 'auckland',
            'auckland hearts women': 'auckland',
            'wellington blaze': 'wellington',
            'wellington blaze women': 'wellington',
            'canterbury magicians': 'canterbury',
            'canterbury magicians women': 'canterbury',
            'central hinds': 'central districts',
            'central hinds women': 'central districts',
            'northern brave women': 'northern districts',
            'otago sparks': 'otago',
            'otago sparks women': 'otago',
            # IPL city spelling update (CREX/official branding -> DB canonical)
            'royal challengers bengaluru': 'royal challengers bangalore',
            'royal challengers bengaluru women': 'royal challengers bangalore',
            # CREX sometimes truncates franchise city from the display name.
            'royal challengers': 'royal challengers bangalore',
            'royal challengers women': 'royal challengers bangalore',
        }
        
        # Common cricket team abbreviations (CREX abbreviation -> full name)
        team_abbreviations = {
            # International teams
            'aus': 'australia', 'ind': 'india', 'eng': 'england', 'pak': 'pakistan',
            'nz': 'new zealand', 'sa': 'south africa', 'wi': 'west indies',
            'sl': 'sri lanka', 'ban': 'bangladesh', 'afg': 'afghanistan',
            'zim': 'zimbabwe', 'ire': 'ireland', 'sco': 'scotland', 'ned': 'netherlands',
            'uae': 'united arab emirates', 'nam': 'namibia', 'oma': 'oman',
            'usa': 'united states of america', 'can': 'canada', 'ken': 'kenya',
            'nep': 'nepal', 'png': 'papua new guinea', 'hk': 'hong kong',
            'tha': 'thailand', 'mas': 'malaysia', 'sin': 'singapore', 'bhu': 'bhutan',
            'mya': 'myanmar', 'jpn': 'japan', 'kor': 'korea', 'idn': 'indonesia',
            'uga': 'uganda', 'tan': 'tanzania', 'rwa': 'rwanda', 'nig': 'nigeria',
            'bot': 'botswana', 'gha': 'ghana', 'cam': 'cameroon', 'moz': 'mozambique',
            'mwi': 'malawi', 'les': 'lesotho', 'esw': 'eswatini', 'swz': 'swaziland',
            'ger': 'germany', 'aut': 'austria', 'ita': 'italy', 'fra': 'france',
            'bel': 'belgium', 'esp': 'spain', 'por': 'portugal', 'cze': 'czech republic',
            'ber': 'bermuda', 'cay': 'cayman islands', 'bar': 'barbados',
            'jam': 'jamaica', 'tto': 'trinidad and tobago', 'guy': 'guyana',
            'lwi': 'leeward islands', 'wwi': 'windward islands',
            # Gulf / Middle East / additional associate nations
            'qat': 'qatar', 'bhr': 'bahrain', 'kwt': 'kuwait', 'sau': 'saudi arabia',
            'mdv': 'maldives', 'irn': 'iran', 'rom': 'romania', 'hun': 'hungary',
            'srb': 'serbia', 'swe': 'sweden', 'den': 'denmark', 'nor': 'norway',
            'fin': 'finland', 'grc': 'greece', 'tur': 'turkey', 'isr': 'israel',
            'arg': 'argentina', 'bra': 'brazil', 'chl': 'chile', 'per': 'peru',
            'mex': 'mexico', 'pan': 'panama', 'cri': 'costa rica', 'blz': 'belize',
            'bah': 'bahamas', 'khm': 'cambodia', 'chn': 'china', 'fji': 'fiji',
            'van': 'vanuatu', 'sam': 'samoa', 'cok': 'cook islands', 'ton': 'tonga',
            'cyp': 'cyprus', 'bgd': 'bangladesh', 'bol': 'bolivia',
            'mng': 'mongolia', 'lux': 'luxembourg', 'mlt': 'malta',
            # NZ domestic (men's)
            # Note: 'can' is reserved for Canada (country), use 'ctb' for Canterbury
            'akl': 'auckland', 'wel': 'wellington', 'ctb': 'canterbury', 'ota': 'otago',
            'cd': 'central districts', 'nd': 'northern districts',
            # NZ Women's Super Smash abbreviations
            'ahw': 'auckland',  # Auckland Hearts Women
            'wbw': 'wellington',  # Wellington Blaze Women
            'cmw': 'canterbury',  # Canterbury Magicians Women
            'chw': 'central districts',  # Central Hinds Women
            'nbw': 'northern districts',  # Northern Brave Women
            'osw': 'otago',  # Otago Sparks Women
            'wfw': 'wellington',
            # Australia domestic
            'nsw': 'new south wales', 'vic': 'victoria', 'qld': 'queensland',
            'tas': 'tasmania', 'wa': 'western australia',
            'ss': 'sydney sixers', 'st': 'sydney thunder', 'ps': 'perth scorchers',
            # BBL only: CREX also uses "MS" for Multan Sultans — prune/contradiction logic applies
            'ms': 'melbourne stars', 'mr': 'melbourne renegades', 'bh': 'brisbane heat',
            'hs': 'hobart hurricanes', 'as': 'adelaide strikers',
            # IPL franchises
            'rcb': 'royal challengers bangalore',
        }
        
        # Handle "A" teams (e.g., "Pakistan A Women", "India A Women")
        # These are development squads that don't have separate DB entries.
        # Map them to the parent team (Pakistan, India, etc.)
        # Also handles abbreviated forms like "PAKW-A", "INDW-A"
        for name in list(team_names):
            name_norm = name.lower().strip()
            # Match patterns like "pakistan a women", "india a women", "pakistan a"
            a_team_match = re.match(r'^(.+?)\s+a(?:\s+women)?$', name_norm)
            if a_team_match:
                parent_name = a_team_match.group(1).strip()
                if parent_name not in [n.lower() for n in team_names]:
                    team_names.append(parent_name)
                    team_names.append(parent_name + ' women')
                    logger.debug(f"Expanded A-team '{name_norm}' to parent '{parent_name}'")
            
            # Also handle hyphenated abbreviated forms: "PAKW-A" -> strip -A -> "PAKW" -> strip W -> "PAK"
            hyphen_a_match = re.match(r'^(.+?)-a$', name_norm, re.I)
            if hyphen_a_match:
                base = hyphen_a_match.group(1).strip()
                # Strip trailing 'w' for women's (pakw -> pak)
                if base.endswith('w') and len(base) > 2:
                    core = base[:-1]
                else:
                    core = base
                # Add both base and core as additional names to try
                for variant in [base, core]:
                    if variant not in [n.lower() for n in team_names]:
                        team_names.append(variant)
                        logger.debug(f"Expanded hyphenated A-team '{name_norm}' to '{variant}'")
        
        # Add aliases for rebranded teams
        for alias_from, alias_to in team_rebrand_aliases.items():
            for name in list(team_names):
                name_norm = name.lower().replace(' women', '').replace('-w', '').strip()
                if alias_from in name_norm:
                    team_names.append(alias_to)
                    team_names.append(alias_to + ' women')
        
        # Expand abbreviations to full team names
        for name in list(team_names):
            name_norm = name.lower().replace(' women', '').replace('-w', '').replace('-a', '').strip()
            # Also strip trailing ' a' for A-teams
            if name_norm.endswith(' a'):
                name_norm = name_norm[:-2].strip()
            # Strip trailing 'w' from merged abbreviations (e.g., 'pakw' -> 'pak')
            if len(name_norm) <= 5 and name_norm.endswith('w') and len(name_norm) > 2:
                name_norm_core = name_norm[:-1]
            else:
                name_norm_core = name_norm
            
            for variant in [name_norm, name_norm_core]:
                if variant in team_abbreviations:
                    full_name = team_abbreviations[variant]
                    if full_name not in [n.lower() for n in team_names]:
                        team_names.append(full_name)
                        team_names.append(full_name + ' women')
                        logger.debug(f"Expanded abbreviation '{variant}' to '{full_name}'")
                    break
        
        team_names = self._prune_conflicting_crex_alias_expansions(team, team_names)
        
        # Direction words that must match exactly
        directions = {'northern', 'southern', 'eastern', 'western', 'central'}
        
        def get_direction(name):
            """Extract direction word from team name."""
            words = name.lower().split()
            for word in words:
                if word in directions:
                    return word
            return None
        
        def _match_against_candidates(candidates, source_label):
            """Try to match team_names against a list of DB team candidates."""
            from difflib import SequenceMatcher
            
            # Exact match on full name + raw abbreviation ONLY first. Prevents alias pollution
            # (e.g. MS→Melbourne Stars) from exact-matching before the real franchise name.
            primary_raw: List[str] = []
            if team.name and str(team.name).strip():
                primary_raw.append(str(team.name).strip())
            if team.abbreviation and str(team.abbreviation).strip():
                ab = str(team.abbreviation).strip()
                if ab.lower() not in {x.lower() for x in primary_raw}:
                    primary_raw.append(ab)

            # Prefer explicit rebrand canonical targets before any raw exact hits.
            # This keeps historical DB anchors stable even if both old/new names exist.
            preferred_exact_names: List[str] = []
            for raw in primary_raw:
                raw_norm = raw.lower().replace(' women', '').replace('-w', '').strip()
                for alias_from, alias_to in team_rebrand_aliases.items():
                    if alias_from in raw_norm and alias_to not in preferred_exact_names:
                        preferred_exact_names.append(alias_to)
                        preferred_exact_names.append(alias_to + ' women')

            for preferred in preferred_exact_names:
                preferred_norm = preferred.lower().replace(' women', '').replace('-w', '').strip()
                preferred_direction = get_direction(preferred)
                for row in candidates:
                    db_name = row['name']
                    db_norm = db_name.lower().strip()
                    db_direction = get_direction(db_name)
                    if preferred_direction and db_direction and preferred_direction != db_direction:
                        continue
                    if preferred_norm == db_norm:
                        logger.info(
                            f"Matched team '{team.name}' to '{db_name}' (preferred rebrand alias, {source_label})"
                        )
                        return (row['team_id'], row['name'])
            
            for row in candidates:
                db_name = row['name']
                db_norm = db_name.lower().strip()
                db_direction = get_direction(db_name)
                for raw in primary_raw:
                    crex_norm = raw.lower().replace(' women', '').replace('-w', '').strip()
                    crex_direction = get_direction(raw)
                    if crex_direction and db_direction:
                        if crex_direction != db_direction:
                            continue
                    if crex_norm == db_norm:
                        logger.info(
                            f"Matched team '{team.name}' to '{db_name}' (exact primary, {source_label})"
                        )
                        return (row['team_id'], row['name'])
            
            best_match = None
            best_score = 0.0
            
            for row in candidates:
                db_name = row['name']
                db_direction = get_direction(db_name)
                
                for crex_name in team_names:
                    crex_norm = crex_name.lower().replace(' women', '').replace('-w', '').strip()
                    db_norm = db_name.lower().strip()
                    
                    crex_direction = get_direction(crex_name)
                    
                    if crex_direction and db_direction:
                        if crex_direction != db_direction:
                            continue
                    
                    if crex_norm == db_norm:
                        logger.info(f"Matched team '{team.name}' to '{db_name}' (exact, {source_label})")
                        return (row['team_id'], row['name'])
                    
                    score = SequenceMatcher(None, crex_norm, db_norm).ratio()
                    if score > best_score:
                        best_score = score
                        best_match = (row['team_id'], row['name'])
            
            if best_match and best_score >= 0.8:
                logger.info(f"Matched team '{team.name}' to '{best_match[1]}' "
                            f"(score: {best_score:.2f}, {source_label})")
                return best_match
            return None
        
        # Pass 1: Match against teams with T20 match history
        result = _match_against_candidates(db_teams, "pass 1: match history")
        if result:
            return result
        
        # Pass 2: Fall back to ALL teams in DB (catches manually-inserted teams)
        logger.info(f"[TEAM MATCH] Pass 1 failed for '{team.name}', trying all teams (pass 2)...")
        with get_db_connection() as conn2:
            cursor2 = conn2.cursor()
            cursor2.execute("SELECT team_id, name FROM teams")
            all_teams = cursor2.fetchall()
        
        from config import KNOWN_ICC_TEAMS
        
        result = _match_against_candidates(all_teams, "pass 2: all teams")
        if result:
            # Check if this team has a note in KNOWN_ICC_TEAMS (e.g. Afghanistan data withholding)
            matched_name_lower = result[1].lower().strip()
            if matched_name_lower in KNOWN_ICC_TEAMS:
                icc_entry = KNOWN_ICC_TEAMS[matched_name_lower]
                if icc_entry.get('note'):
                    warn_msg = (
                        f"'{result[1]}' matched with estimated ELO (no match history). "
                        f"{icc_entry['note']}"
                    )
                    self._warnings.append(warn_msg)
                    logger.info(f"[TEAM MATCH] Added note for '{result[1]}': {icc_entry['note']}")
            return result
        
        # Pass 3: Known ICC teams safety net -- auto-create if recognized
        team_name_lower = team.name.lower().strip()
        # Also check expanded team_names (which include abbreviation expansions)
        matched_icc_key = None
        for candidate in team_names:
            candidate_norm = candidate.lower().replace(' women', '').replace('-w', '').strip()
            if candidate_norm in KNOWN_ICC_TEAMS:
                matched_icc_key = candidate_norm
                break
        
        if matched_icc_key:
            icc_info = KNOWN_ICC_TEAMS[matched_icc_key]
            canonical_name = matched_icc_key.title()
            # Handle multi-word names
            if matched_icc_key == 'united arab emirates':
                canonical_name = 'United Arab Emirates'
            elif matched_icc_key == 'united states of america':
                canonical_name = 'United States of America'
            elif matched_icc_key == 'new zealand':
                canonical_name = 'New Zealand'
            elif matched_icc_key == 'south africa':
                canonical_name = 'South Africa'
            elif matched_icc_key == 'sri lanka':
                canonical_name = 'Sri Lanka'
            elif matched_icc_key == 'west indies':
                canonical_name = 'West Indies'
            elif matched_icc_key == 'hong kong':
                canonical_name = 'Hong Kong'
            elif matched_icc_key == 'papua new guinea':
                canonical_name = 'Papua New Guinea'
            
            logger.warning(
                f"[ICC SAFETY NET] '{team.name}' is a known ICC team but not in database. "
                f"Auto-creating '{canonical_name}' with tier={icc_info['tier']}."
            )
            
            with get_db_connection() as conn3:
                cursor3 = conn3.cursor()
                try:
                    cursor3.execute("""
                        INSERT INTO teams (name, country_code, is_international, team_type, tier, tier_notes)
                        VALUES (?, ?, 1, ?, ?, ?)
                    """, (
                        canonical_name,
                        canonical_name[:3].upper(),
                        icc_info['team_type'],
                        icc_info['tier'],
                        f"Auto-created by ICC safety net (was missing from database)"
                    ))
                    new_team_id = cursor3.lastrowid
                    
                    # Insert default ELO
                    elo_col = f'default_elo_t20_{gender}'
                    default_elo = icc_info.get(elo_col, 1500.0)
                    cursor3.execute("""
                        INSERT INTO team_current_elo (team_id, elo_t20_male, elo_odi_male)
                        VALUES (?, ?, ?)
                    """, (new_team_id, icc_info.get('default_elo_t20_male', 1500.0),
                          icc_info.get('default_elo_odi_male', 1450.0)))
                    
                    conn3.commit()
                    warn_msg = (
                        f"'{canonical_name}' was not in the database and was auto-created "
                        f"with estimated ELO {icc_info.get('default_elo_t20_male', 1500.0):.0f} (tier {icc_info['tier']}). "
                        f"Prediction reliability may be reduced."
                    )
                    if icc_info.get('note'):
                        warn_msg += f" Note: {icc_info['note']}"
                    logger.warning(f"[ICC SAFETY NET] Created team '{canonical_name}' (id={new_team_id}, "
                                   f"tier={icc_info['tier']}, T20m ELO={icc_info.get('default_elo_t20_male', 1500.0)})")
                    self._warnings.append(warn_msg)
                    return (new_team_id, canonical_name)
                except Exception as e:
                    logger.error(f"[ICC SAFETY NET] Failed to auto-create team '{canonical_name}': {e}")
                    conn3.rollback()
        
        warn_msg = (
            f"'{team.name}' could not be matched to any team in the database. "
            f"Using default ELO (1500). Prediction will be unreliable."
        )
        logger.warning(f"No database match for team: {team.name}")
        self._warnings.append(warn_msg)
        return None
    
    def match_players_to_db(self, team: CREXTeam, db_team_name: str, gender: str = 'male') -> List[CREXPlayer]:
        """
        Match CREX players to database players.

        For each player:
        - Strategy 0: crex_id O(1) lookup (fastest, used after first encounter)
        - Strategy 1-4: name fuzzy matching (team-scoped then global fallback)
        - On successful match: persist crex_id to players row for future lookups
        - On failed match: INSERT a stub player with team-calibrated ELO so the
          player reaches the simulator rather than being silently dropped
        
        Args:
            team: CREX team with players
            db_team_name: Matched database team name
            gender: 'male' or 'female'
            
        Returns:
            Players with db_player_id populated where matched (or stub-registered)
        """
        if not team or not team.players:
            return []
        
        if self._name_matcher is None:
            self._name_matcher = PlayerNameMatcher()
        
        # Lazy-fetch team ELO once only if stub registration is needed
        _team_elo: Optional[float] = None

        def _resolve_team_elo() -> float:
            nonlocal _team_elo
            if _team_elo is not None:
                return _team_elo
            elo_col = f'elo_t20_{gender}'
            try:
                with get_db_connection() as conn:
                    cur = conn.cursor()
                    cur.execute(
                        f"SELECT COALESCE(tce.{elo_col}, 1500) "
                        f"FROM team_current_elo tce "
                        f"JOIN teams t ON tce.team_id = t.team_id "
                        f"WHERE t.name = ?",
                        (db_team_name,)
                    )
                    row = cur.fetchone()
                    _team_elo = float(row[0]) if row else 1500.0
            except Exception as exc:
                logger.warning(f"[STUB] Could not fetch team ELO for '{db_team_name}': {exc}")
                _team_elo = 1500.0
            return _team_elo

        matched_players = []
        new_stubs = 0

        for player in team.players:
            # Pass crex_id so Strategy 0 fires when the player is already registered
            result = self._name_matcher.find_player(
                player.name,
                db_team_name,
                crex_id=player.crex_id
            )
            
            # Global fallback (franchise / loan players): only when there is no crex_id.
            # When crex_id IS available and team-scoped search failed, skip global fuzzy
            # matching — the 0.7 threshold can produce cross-team false positives (e.g.
            # "Sacha De Alwis" → "Saad Ali" at 0.73).  Stub registration is safer.
            if not result and db_team_name and not player.crex_id:
                result = self._name_matcher.find_player(
                    player.name,
                    None
                )
                if result:
                    logger.debug(
                        f"Matched '{player.name}' to '{result.db_name}' "
                        f"via global search (not found under {db_team_name})"
                    )
            
            if result:
                player.db_player_id = result.player_id
                logger.debug(f"Matched '{player.name}' to '{result.db_name}' (ID: {result.player_id})")
                
                # Persist crex_id → player_id link so future scrapes skip fuzzy matching
                if player.crex_id and result.method != 'crex_id':
                    try:
                        with get_db_connection() as conn:
                            conn.execute(
                                "UPDATE players SET crex_player_id = ?, updated_at = CURRENT_TIMESTAMP "
                                "WHERE player_id = ? AND crex_player_id IS NULL",
                                (player.crex_id, result.player_id)
                            )
                            conn.commit()
                        # Update in-memory cache so subsequent players in this session benefit
                        cache_entry = self._name_matcher._player_cache.get(result.player_id, {})
                        cache_entry['crex_player_id'] = player.crex_id
                        self._name_matcher._crex_id_to_player[player.crex_id] = cache_entry
                        logger.debug(
                            f"[CREX_ID] Saved crex_id '{player.crex_id}' → player {result.player_id} "
                            f"({result.db_name})"
                        )
                    except Exception as exc:
                        logger.debug(f"[CREX_ID] Could not save crex_id for player {result.player_id}: {exc}")

            else:
                # No name match — register a stub so this player reaches the simulator
                if player.crex_id:
                    try:
                        team_elo = _resolve_team_elo()
                        elo_bat  = f'batting_elo_t20_{gender}'
                        elo_bowl = f'bowling_elo_t20_{gender}'
                        elo_ovr  = f'overall_elo_t20_{gender}'

                        with get_db_connection() as conn:
                            cur = conn.cursor()

                            cur.execute(
                                "INSERT INTO players (name, country, crex_player_id, is_active) "
                                "VALUES (?, ?, ?, 1)",
                                (player.name, db_team_name, player.crex_id)
                            )
                            new_id = cur.lastrowid

                            cur.execute(
                                f"INSERT INTO player_current_elo "
                                f"    (player_id, {elo_bat}, {elo_bowl}, {elo_ovr}) "
                                f"VALUES (?, ?, ?, ?)",
                                (new_id, team_elo, team_elo, team_elo)
                            )

                            conn.commit()

                        player.db_player_id = new_id
                        new_stubs += 1
                        logger.info(
                            f"[STUB] Registered '{player.name}' (crex_id={player.crex_id}) "
                            f"for {db_team_name} as player_id={new_id}, ELO={team_elo:.0f}"
                        )

                        # Populate in-memory caches immediately so same-session matches find it
                        stub_entry = {
                            'player_id': new_id,
                            'name': player.name,
                            'espn_player_id': None,
                            'crex_player_id': player.crex_id,
                            'team_name': db_team_name,
                            'gender': gender,
                        }
                        self._name_matcher._player_cache[new_id] = stub_entry
                        self._name_matcher._crex_id_to_player[player.crex_id] = stub_entry
                        if db_team_name not in self._name_matcher._team_players:
                            self._name_matcher._team_players[db_team_name] = []
                        self._name_matcher._team_players[db_team_name].append(stub_entry)

                    except Exception as exc:
                        logger.warning(
                            f"[STUB] Could not register stub for '{player.name}' "
                            f"(crex_id={player.crex_id}): {exc}"
                        )
                else:
                    logger.warning(
                        f"Could not match player: '{player.name}' (team: {db_team_name}) "
                        f"— no crex_id available, cannot register stub"
                    )

            matched_players.append(player)
        
        matched_count = sum(1 for p in matched_players if p.db_player_id)
        logger.info(
            f"Matched {matched_count}/{len(matched_players)} players for {db_team_name} "
            f"({new_stubs} new stub(s) registered)"
        )
        
        return matched_players


# ============================================================================
# Convenience Functions
# ============================================================================

_scraper_instance = None


def get_crex_scraper() -> CREXScraper:
    """Get or create singleton scraper instance."""
    global _scraper_instance
    if _scraper_instance is None:
        _scraper_instance = CREXScraper()
    return _scraper_instance


# ============================================================================
# Main (for testing)
# ============================================================================

if __name__ == "__main__":
    # Test the scraper
    logging.basicConfig(level=logging.INFO)
    
    scraper = CREXScraper(request_delay=0.5)
    
    print("=" * 70)
    print("CREX SCRAPER TEST")
    print("=" * 70)
    
    # Test 1: Get schedule
    print("\n--- T20 Schedule ---")
    matches = scraper.get_schedule(formats=['T20'])
    print(f"Found {len(matches)} T20 matches")
    
    for m in matches[:5]:
        print(f"\n  {m.title}")
        print(f"    Series: {m.series_name}")
        print(f"    Match: {m.match_type}")
        print(f"    Gender: {m.gender}")
        print(f"    Time: {m.start_time or 'TBD'}")
        print(f"    URL: {m.match_url[:60]}...")
    
    # Test 2: Get match details for first match with a URL
    if matches:
        for match in matches[:3]:
            if match.match_url:
                print(f"\n\n--- Match Details: {match.title} ---")
                details = scraper.get_match_details(match.match_url)
                
                if details:
                    print(f"\nMatch: {details.title}")
                    print(f"Series: {details.series_name}")
                    print(f"Type: {details.match_type}")
                    print(f"Date: {details.start_date} {details.start_time or ''}")
                    
                    if details.venue:
                        print(f"\nVenue: {details.venue.name}")
                        print(f"  City: {details.venue.city}")
                    
                    if details.venue_stats:
                        print(f"\nVenue Stats:")
                        print(f"  Matches: {details.venue_stats.matches_played}")
                        print(f"  Bat First Win: {details.venue_stats.win_bat_first_pct}%")
                        print(f"  Avg 1st Innings: {details.venue_stats.avg_first_innings}")
                    
                    for i, team in enumerate([details.team1, details.team2], 1):
                        if team:
                            print(f"\nTeam {i}: {team.name}")
                            print(f"  Players: {len(team.players)}")
                            for p in team.players[:5]:
                                captain_str = " (C)" if p.is_captain else ""
                                overseas_str = " ✈️" if p.is_overseas else ""
                                print(f"    - {p.name}{captain_str}{overseas_str}: {p.role}")
                
                break  # Just test one match
