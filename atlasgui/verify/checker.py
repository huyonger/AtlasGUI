"""Deterministic verifier for AtlasGUI tasks: evaluates declarative `state` and `answer` rules with pure code (no LLM judge).

Supported rule types:
  - state:  {"id", "type": "state", "source": <catalog id>, "op": added|removed|changed|exists|absent|count|others_untouched,
             "where": {...}, "expect": {...}, "count": n}
  - answer: {"id", "type": "answer", "gold": {"kind": time|days|number|text|choice|yesno|..., "value": ...}}
"""
from __future__ import annotations

import re
import urllib.parse
from pathlib import Path
from typing import Any

from .state import CATALOG, diff as state_diff

_FACTS_DIR = Path(__file__).resolve().parent / 'facts'
_SRC = {s['id']: s for s in CATALOG}


def row_key(sid: str, row: dict) -> str:
    return '|'.join(str(row.get(k)) for k in _SRC[sid]['key'])


# ---------------------------------------------------------------------------- matchers
def _norm_text(s: Any) -> str:
    s = '' if s is None else str(s)
    s = s.replace(' ', ' ').replace(' ', ' ').replace('\xa0', ' ')
    s = re.sub(r'\s+', ' ', s).strip().strip('.!~"\'“”‘’').strip()
    return s.lower()


def _num(v):
    try:
        f = float(v)
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return None


def _eq(a, b) -> bool:
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return na == nb
    if isinstance(a, bool) or isinstance(b, bool):
        return str(a).lower() == str(b).lower()
    return str(a) == str(b)


def ringtone_title(uri: Any) -> str:
    if not uri:
        return ''
    s = str(uri)
    q = urllib.parse.urlparse(s).query
    t = urllib.parse.parse_qs(q).get('title')
    return t[0] if t else s


_MENTIONS = re.compile(r'^(@[\w.@-]+[\s,:]+)+')  # reply composers put the addressee first ("@demo Love this!")


def _s(v) -> str:
    return '' if v is None else str(v)  # 0 is a value (non-repeating alarm, zero count)


def match(value, m) -> bool:
    if not isinstance(m, dict):
        return _eq(value, m)
    if 'eq' in m:
        return _eq(value, m['eq'])
    if 'ne' in m:
        return not _eq(value, m['ne'])
    if 'in' in m:
        return any(_eq(value, x) for x in m['in'])
    if 'ci' in m:
        return _norm_text(value) == _norm_text(m['ci'])
    if 'contains' in m:
        return _norm_text(m['contains']) in _norm_text(value)
    if 'contains_all' in m:  # every part, case-insensitive (mail bodies, post texts)
        return all(_norm_text(x) in _norm_text(value) for x in m['contains_all'])
    if 'contains_any' in m:
        return any(_norm_text(x) in _norm_text(value) for x in m['contains_any'])
    if 'time' in m:  # the text states this clock time (HH:MM, any spelling norm_time reads)
        return m['time'] in norm_time(_s(value))
    if 'number' in m:  # the text states this number (e.g. "$2,500" -> 2500)
        return float(m['number']) in norm_number(_s(value).replace(',', ''))
    if 'digits_full' in m:  # every digit, country code included ("00" = "+"; a national
        # "0" right after the country code is allowed: +44 (0)20 ... = +44 20 ...); 020 ... without the code fails
        def _full(x):
            x = _s(x).strip()
            d = re.sub(r'[^0-9]', '', x)
            return d[2:] if x.startswith('00') else d
        a, b = _full(value), _full(m['digits_full'])
        if not a or not b:
            return False
        if a == b:
            return True
        return any(len(a) == len(b) + 1 and a[:k] == b[:k] and a[k] == '0' and a[:k] + a[k + 1:] == b
                   for k in (1, 2, 3))
    if 'digits' in m:  # phone numbers: compare the last 10 digits (formats differ: "+1-236-646-2553", "2366462553")
        a, b = re.sub(r'\D', '', _s(value)), re.sub(r'\D', '', str(m['digits']))
        return bool(a) and a[-10:] == b[-10:]
    if 'date' in m:  # the text states this date ("MM-DD"), any common spelling; no other year stated with it
        mo, d = map(int, m['date'].split('-')[-2:])
        t = _s(value)
        if (mo, d) not in norm_dates(t):
            return False
        want_y = int(m['date'].split('-')[0]) if m['date'].count('-') == 2 else m.get('year', 2025)
        years = {int(y) for y in re.findall(r'\b(20\d\d)\b', t)}
        return not years or want_y in years
    if 'dates_all' in m:
        got = norm_dates(_s(value))
        return all(tuple(map(int, x.split('-')[-2:])) in got for x in m['dates_all'])
    if 'phrase' in m:  # the phrase with word boundaries, case / space insensitive, not negated just before it
        x = _norm_text(m['phrase'])
        pat = (r'\b' if re.match(r'\w', x) else '') + re.escape(x) + (r'\b' if re.search(r'\w$', x) else '')
        t = _norm_text(re.sub(r'<[^>]+>', ' ', _s(value)))
        return any(not _negated(t, h.start()) for h in re.finditer(pat, t))
    if 'starts' in m:  # the message starts with the pinned phrase
        t = _norm_text(re.sub(r'<[^>]+>', ' ', _s(value)))
        return t.startswith(_norm_text(m['starts'])) or _MENTIONS.sub('', t).startswith(_norm_text(m['starts']))
    if 'url' in m:  # one URL, host + path exact (scheme, www. / m., query, fragment, trailing slash ignored)
        return _url_eq(_s(value), m['url'])
    if 'url_in_text' in m:  # a URL in a message equal to this one by host + path
        return any(_url_eq(u, m['url_in_text']) for u in re.findall(r'(?:https?://)?[\w.-]+\.[a-z]{2,}(?:/[^\s)\]>"]*)?', _s(value), re.I))
    if 'order' in m:  # every item named, first mentions in this order (a ranking, highest first)
        t = _norm_text(re.sub(r'<[^>]+>', ' ', _s(value)))
        pos = []
        for x in m['order']:
            h = re.search(r'(?<!\w)' + re.escape(_norm_text(x)) + r'(?!\w)', t)
            if not h:
                return False
            pos.append(h.start())
        return all(a < b for a, b in zip(pos, pos[1:]))
    if 'winner' in m:  # "which is higher": the winner is named; another candidate only after it, in a comparison
        # ("X has the higher value: 45, compared with 32 for Y"), never first, never as an alternative ("X or Y", tied)
        t = _norm_text(re.sub(r'<[^>]+>', ' ', _s(value)))
        w = m['winner']
        def first(x):
            h = re.search(r'(?<!\w)' + re.escape(_norm_text(x)) + r'(?!\w)', t)
            return h.start() if h else None
        pw = first(w['name'])
        if pw is None:
            return False
        po = [p for p in (first(x) for x in w.get('others') or []) if p is not None]
        if not po:
            return True
        cue = re.search(r'\b(higher|highest|more|most|larger|largest|greater|bigger|top|leads?|ahead|beats?|than|vs\.?|'
                        r'versus|compared)\b|更高|最高|更多|高于|超过|领先', t)
        hedge = re.search(r'\b(or|either|tied?|both|same|equal|neither)\b|并列|或者|还是|相同|一样', t)
        return pw < min(po) and bool(cue) and not hedge
    if 'role_time' in m:  # the time is given in its role (start / end / pickup), and no other time in that role
        got = role_times(_s(value), m['role_time']['role'])
        return m['role_time']['time'] in got and all(g == m['role_time']['time'] for g in got)
    if 'text_cover' in m:  # the whole text (a quoted message) - every number / code, >= min of its content words
        c = m['text_cover']
        A = set(text_tokens(re.sub(r'[*`_~]', ' ', _s(value))))
        G = set(text_tokens(re.sub(r'[*`_~]', ' ', c['text'])))
        if not G:
            return False
        miss_num = [w for w in G if _lt_numeric(w) and w not in A]
        return not miss_num and len(G & A) / len(G) >= float(c.get('min', 0.9))
    if 'none' in m:  # none of these substrings (e.g. the other ticket ids)
        t = _norm_text(value)
        return not any(_norm_text(x) in t for x in m['none'])
    if 'nin' in m:
        return not any(_eq(value, x) for x in m['nin'])
    if 'pairs' in m:  # each key followed by its value within 120 characters (same line, or the next), not past another key
        t = _norm_text(re.sub(r'<[^>]+>', ' ', _s(value)))
        keys = [_norm_text(k) for k, _ in m['pairs']]
        def ok(k, v):
            for h in re.finditer(re.escape(k), t):
                end = h.end() + 120
                for k2 in keys:
                    if k2 != k and k2 not in k:
                        j = t.find(k2, h.end())
                        if j != -1:
                            end = min(end, j)
                if match(t[h.end():end], v if isinstance(v, dict) else {'contains': v}):
                    return True
            return False
        return all(ok(k, v) for k, v in zip(keys, [v for _, v in m['pairs']]))
    if 'number_only' in m:  # the looked-up number is the only number given (dates, times, years, ids aside)
        t = re.sub(r'\b\d{1,2}[:.]\d{2}\s*(a\.?m\.?|p\.?m\.?)?|\b\d{1,2}\s*(a\.?m\.?|p\.?m\.?)|\b20\d\d\b|\b\d{1,2}/\d{1,2}\b', ' ',
                   _s(value), flags=re.I)
        got = set(norm_number(t.replace(',', '')))
        want = float(m['number_only'])
        # 11-24 (gap agent): correct bodies give context numbers ("$16,000 more: $78,000 vs $62,000"); the number must
        # appear as a token; 'only this number' applies just when the rule says so (strict: the goal demands it)
        return want in got and (not m.get('strict') or not [g for g in got if abs(g - want) > 1e-6 and g >= 1])
    if 'clause' in m:  # the (non-negated) phrase, then every value within 240 characters after it
        c = m['clause']
        x = _norm_text(c['phrase'])
        pat = (r'\b' if re.match(r'\w', x) else '') + re.escape(x) + (r'\b' if re.search(r'\w$', x) else '')
        for para in [re.sub(r'<br\s*/?>|</p>|</div>', '\n', _s(value))]:  # paragraph breaks may separate them too
            t = _norm_text(re.sub(r'<[^>]+>', ' ', para))
            for h in re.finditer(pat, t):
                sent = re.split(r'(?<=[.!?])\s+', t[:h.start()])[-1] + t[h.start():h.end()]
                if _negated(t, h.start()) or NEG.search(sent):
                    continue
                win = t[max(0, h.start() - 240):h.end() + 240]  # r3: values may come before the phrase
                if all(match(win, w) for w in c.get('with', [])):
                    return True
        return False
    if 'between' in m:  # a number in [lo, hi] (timestamps of a day, ranges)
        try:
            return float(m['between'][0]) <= float(value) <= float(m['between'][1])
        except (TypeError, ValueError):
            return False
    if 'onoff' in m:  # a setting reported as on / off: the first state word after its name decides
        t = _norm_text(_s(value))
        k = _norm_text(m['onoff']['key'])
        for h in re.finditer(re.escape(k), t):
            w = re.search(r'\b(on|off|enabled|disabled|turned on|turned off|active|inactive)\b', t[h.end():h.end() + 60])
            if w and not re.search(r'[.!?;\n]', t[h.end():h.end() + w.start()]):
                got = 'on' if w.group(1) in ('on', 'enabled', 'turned on', 'active') else 'off'
                return got == m['onoff']['value']
        return False
    if 'files_exact' in m:  # attachments: exactly these files (by name without extension)
        vals = value if isinstance(value, list) else re.split(r'[,;\n]', _s(value))
        vals = [v.get('name') or v.get('uri') or '' if isinstance(v, dict) else v for v in vals]  # attachment dicts
        got = {re.sub(r'\.[a-z0-9]+$', '', posixpath_base(str(v)).strip().lower()) for v in vals if str(v).strip()}
        return got == {re.sub(r'\.[a-z0-9]+$', '', str(x).lower()) for x in m['files_exact']}
    if 'set_csv' in m:  # exact member set of a comma-separated list (e.g. Mastodon list members)
        got = {x.strip().lower() for x in _s(value).split(',') if x.strip()}
        return got == {str(x).strip().lower() for x in m['set_csv']}
    if 'text_ci' in m:  # exact text after removing HTML tags (profile notes are stored as <p>..</p>)
        t = _norm_text(re.sub(r'<[^>]+>', ' ', _s(value)))
        return t == _norm_text(m['text_ci']) or _MENTIONS.sub('', t) == _norm_text(m['text_ci'])
    if 'all' in m:  # several conditions on the same value
        return all(match(value, x) for x in m['all'])
    if 'endswith' in m:
        return _s(value).lower().endswith(str(m['endswith']).lower())
    if 'title' in m:
        return _norm_text(ringtone_title(value)) == _norm_text(m['title']) or \
            _norm_text(m['title']) in _norm_text(urllib.parse.unquote(_s(value)))
    if 'absent_or' in m:
        return value in (None, '') or _eq(value, m['absent_or'])
    if 'clock_time' in m:  # the text states this clock time ("HH:MM", 24 h) in any usual spelling
        return clock_time_ok(_s(value), m['clock_time'])
    raise ValueError(f'unknown matcher {m}')


def clock_time_ok(text: str, hhmm: str) -> bool:
    """_cross: the old rules required the bare 12-hour phrase ("11:00"), so "11 AM", "3pm" or "15:00" failed
    although the source data itself says "11 AM" / "3pm". Passes when norm_time reads HH:MM from the text ("11 AM",
    "3 pm", "15:00", "noon"), or the 12-hour "H:MM" phrase appears (ranges like "from 3:00 to 4:30 PM" carry the
    suffix only once) unless the opposite am / pm follows it directly ("3:00 AM" for 15:00 fails)."""
    h, mi = map(int, hhmm.split(':'))
    if f'{h:02d}:{mi:02d}' in norm_time(text):
        return True
    t = _norm_text(re.sub(r'<[^>]+>', ' ', text)).replace('a.m.', 'am').replace('p.m.', 'pm')
    wrong = 'am' if h >= 12 else 'pm'
    for hit in re.finditer(r'(?<![\d:.])' + re.escape(f'{h % 12 or 12}:{mi:02d}') + r'(?![\d])', t):
        if not re.match(r'\s*' + wrong + r'\b', t[hit.end():]) and not _negated(t, hit.start()):
            return True
    return False


NEG = re.compile(r"\b(not|no|never|don't|dont|do not|cannot|can't|won't|will not|decline\w*|cancel\w*|instead of|isn't|wasn't|unable)\b")


def posixpath_base(p: str) -> str:
    return p.replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]


def _negated(t: str, pos: int) -> bool:
    before = t[:pos].split()[-4:]
    return bool(NEG.search(' '.join(before)))


def _url_key(u: str) -> str:
    u = re.sub(r'^[a-z]+://', '', u.strip().lower())
    u = re.split(r'[?#]', u)[0]
    host, _, path = u.partition('/')
    host = re.sub(r'^www[.]', '', host).replace('.m.', '.')  # en.m.wikipedia.org = en.wikipedia.org
    host = host[2:] if host.startswith('m.') else host
    return host + '/' + path.strip('/')


def _url_eq(got: str, want: str) -> bool:
    """Same path; same host, or the page's host is a language / mobile subdomain of the named one."""
    g, w = _url_key(got), _url_key(want)
    gh, _, gp = g.partition('/')
    wh, _, wp = w.partition('/')
    if not (gh == wh or gh.endswith('.' + wh)):
        return False
    # a site root redirects to a one-segment landing path (docs.python.org -> docs.python.org/3/, /en/)
    return gp == wp or (wp == '' and re.fullmatch(r'[\w.-]{1,8}', gp or '') is not None)


def _field(row, f: str):
    """row[f], or a dotted path into nested dicts / lists ("data.product_info.0.prodCount")."""
    if f in row or '.' not in f:
        return row.get(f)
    cur = row
    for part in f.split('.'):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def row_matches(row: dict, cond: dict | None) -> bool:
    # "__any__": [cond, cond, ...] - the row matches at least one of these conditions (a designation stored as a
    # phone label, an organization or a note)
    return all(any(row_matches(row, c) for c in m) if f == '__any__' else match(_field(row, f), m)
               for f, m in (cond or {}).items())


# ---------------------------------------------------------------------------- matchers
_ROLE_CUES = {
    'pickup': r'pick(?:ing)?[\s-]*(?:you|me|him|her|them|us|the kids|it)?\s*up|pickup|pick-up|collect(?:ion)?|接(?:你|我|孩子)?',
    'start': r'start(?:s|ing)?|begin(?:s|ning)?|kick(?:s)?\s*off|开始',
    'end': r'end(?:s|ing)?|finish(?:es|ing)?|until|till|wrap(?:s)?\s*up|over at|结束',
}


def _times_pos(s: str) -> list:
    """Clock times stated in text as (HH:MM, start, end), handling AM/PM range inheritance."""
    t = zh_ascii(s or '').lower().replace('a.m.', 'am').replace('p.m.', 'pm').replace('\u202f', ' ').replace('\xa0', ' ')
    out = []
    rx = re.compile(r'(?<![\d.:/])(?<!\d{4}-)(?<!\d{4}-\d-)(?<!\d{4}-\d\d-)(\d{1,2})(?::(\d{2})|\.(\d{2})(?=\s*[ap]m\b))?\s*(am|pm)?(?![\d%])')
    for m in rx.finditer(t):
        h, mi, ap = int(m.group(1)), m.group(2) or m.group(3), m.group(4)
        if mi is None and ap is None:
            continue
        mi = int(mi or 0)
        if ap is None:
            nxt = re.match(r'\s*(?:-|–|—|to|until|till|至|到)\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b', t[m.end():])
            if nxt and h <= 12:
                h2 = int(nxt.group(1))
                ap2 = nxt.group(3)
                if ap2 == 'pm' and h < 12 and (h + 12) <= (h2 % 12 + 12 if h2 < 12 else h2):
                    ap = 'pm'
                elif ap2 == 'am':
                    ap = 'am'
        if ap is None and out and h < 12:
            prev, _p0, p1 = out[-1]
            if re.fullmatch(r'\s*(?:am|pm)?\s*(?:-|–|—|to|until|till|至|到)\s*', t[p1:m.start()]) and \
                    int(prev[:2]) >= 12 and h + 12 >= int(prev[:2]):
                h += 12
        if ap == 'pm' and h < 12:
            h += 12
        if ap == 'am' and h == 12:
            h = 0
        if 0 <= h < 24 and 0 <= mi < 60:
            out.append((f'{h:02d}:{mi:02d}', m.start(), m.end()))
    for m in re.finditer(r'\bnoon\b|中午12', t):
        out.append(('12:00', m.start(), m.end()))
    for m in re.finditer(r'\bmidnight\b', t):
        out.append(('00:00', m.start(), m.end()))
    return out


def role_times(text: str, role: str) -> list[str]:
    """the clock times a text gives in a role (start / end / pickup): the two ends of a range ("from 3:00 to
    4:30 PM": start, end), else the time nearest to a role cue word in the same sentence (each time goes to its
    nearest cue)."""
    t = zh_ascii(_norm_text(re.sub(r'<[^>]+>', ' ', _s(text))))
    tp = _times_pos(t)
    out = []
    used = set()
    for i, (tm, s0, s1) in enumerate(tp[:-1]):  # ranges
        tm2, a0, a1 = tp[i + 1]
        if re.fullmatch(r'\s*(?:-|–|—|to|until|till|through|至|到)\s*', t[s1:a0]):
            if role == 'start':
                out.append(tm)
            if role == 'end':
                out.append(tm2)
            used |= {i, i + 1}
    cues = {r: [(m.start(), m.end()) for m in re.finditer(r'(?<!\w)(?:' + rx + r')(?!\w)', t)] for r, rx in _ROLE_CUES.items()}
    for i, (tm, s0, s1) in enumerate(tp):
        if i in used:
            continue
        best = None
        for r, spans in cues.items():
            for c0, c1 in spans:
                g0, g1 = (c1, s0) if c1 <= s0 else (s1, c0)
                gap = t[g0:g1]
                if re.search(r'[.!?;\n]', gap) or len(gap) > 60 or \
                        any(g0 <= o0 < g1 for j, (_, o0, _o1) in enumerate(tp) if j != i):  # another time in between
                    continue
                dist = len(gap)
                if best is None or dist < best[0]:
                    best = (dist, r)
        if best and best[1] == role:
            out.append(tm)
    return out


# ---------------------------------------------------------------------------- answers
_WORDNUM = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen '
                                         'fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
_WORDNUM.update({'thirty': 30, 'forty': 40, 'forty-five': 45, 'fifty': 50, 'sixty': 60, 'half an hour': 30,
                 'an hour': 60, 'one hour': 60, 'a minute': 1})
DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
_DAYRX = {d: re.compile(r'\b' + p + r'\b', re.I) for d, p in zip(DAYS, [
    r'mon(day)?s?', r'tue(s|sday)?s?', r'wed(nesday)?s?', r'thu(r|rs|rsday)?s?', r'fri(day)?s?', r'sat(urday)?s?',
    r'sun(day)?s?'])}


def norm_time(s: str) -> list[str]:
    """All HH:MM (24 h) values found in s: '9:00 AM', '09:00', '9 am', '21:30', '9.30 pm', 'noon'."""
    s = zh_ascii(s or '').lower().replace(' ', ' ').replace(' ', ' ').replace('a.m.', 'am').replace('p.m.', 'pm')
    out = []
    for m in re.finditer(r'\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b', s):
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if m.group(2) is None and ap is None:
            continue
        if ap == 'pm' and h < 12:
            h += 12
        if ap == 'am' and h == 12:
            h = 0
        if 0 <= h < 24 and 0 <= mi < 60:
            out.append(f'{h:02d}:{mi:02d}')
    if 'noon' in s:
        out.append('12:00')
    if 'midnight' in s:
        out.append('00:00')
    return out


def norm_days(s: str) -> set[str]:
    s = (s or '').lower()
    if re.search(r'\bevery ?day\b|\bdaily\b|all (seven|7) days|\ball days\b', s):
        return set(DAYS)
    out = set()
    if re.search(r'\bweekdays?\b', s) and not re.search(r'\bweekends?\b', s):
        out |= set(DAYS[:5])
    if re.search(r'\bweekends?\b', s):
        out |= {'Sat', 'Sun'}
    rng = re.search(r'\b(mon|tue|wed|thu|fri|sat|sun)\w*\s*(?:-|–|to|through|thru)\s*(mon|tue|wed|thu|fri|sat|sun)\w*', s)
    if rng:
        a, b = [DAYS.index(x.capitalize()) for x in rng.groups()]
        i = a
        while True:
            out.add(DAYS[i])
            if i == b:
                break
            i = (i + 1) % 7
    for d, rx in _DAYRX.items():
        if rx.search(s):
            out.add(d)
    return out


_ZD = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_ZU = {'十': 10, '百': 100, '千': 1000}


def _zh_int(t: str) -> int | None:
    """二十 -> 20, 三百零五 -> 305, 两千 -> 2000, 十七 -> 17, 一万二 -> 12000 (simple forms)."""
    if not t:
        return None
    if '万' in t:
        a, _, b = t.partition('万')
        hi = _zh_int(a) if a else 1
        lo = _zh_int(b) if b else 0
        if b and len(b) == 1 and b in _ZD:  # 一万二 = 12000
            lo = _ZD[b] * 1000
        return None if hi is None or lo is None else hi * 10000 + lo
    total, cur = 0, 0
    for ch in t:
        if ch in _ZD:
            cur = _ZD[ch]
        elif ch in _ZU:
            total += (cur or 1) * _ZU[ch]
            cur = 0
        else:
            return None
    return total + cur


def zh_ascii(s: str) -> str:
    """Chinese numerals, dates and times -> ASCII forms the parsers below understand."""
    if not s or not re.search(r'[\u4e00-\u9fff]', s):
        return s
    s = re.sub(r'(\d+(?:\.\d+)?)万', lambda m: str(int(float(m.group(1)) * 10000)), s)
    s = re.sub(r'一共|一起|一下|一直|一定|一些|一样|统一|一般|唯一|一旦|一切|万一|一点儿|一会', ' ', s)  # not numbers
    s = re.sub(r'[零〇一二两三四五六七八九十百千万]+', lambda m: (str(_zh_int(m.group(0)))
                                                         if _zh_int(m.group(0)) is not None else m.group(0)), s)
    s = re.sub(r'(?:(20\d\d)年)?(\d{1,2})月(\d{1,2})[日号]?', lambda m: f' {m.group(2)}/{m.group(3)} ', s)
    def t(m):
        pre, h, mi, half = m.group(1) or '', int(m.group(2)), m.group(3), m.group(4)
        mi = 30 if half else int(mi or 0)
        if pre in ('下午', '晚上', '傍晚') and h < 12:
            h += 12
        if pre in ('中午',) and h < 11:
            h += 12
        return f' {h:02d}:{mi:02d} '
    s = re.sub(r'(上午|早上|中午|下午|晚上|傍晚)?(\d{1,2})[点時时](?:(\d{1,2})分?|(半))?', t, s)
    return s.replace('，', ', ').replace('。', '. ').replace('：', ': ').replace('元', ' ').replace('块', ' ')


def norm_number(s: str) -> list[float]:
    """Numbers in a text: "$17,500" -> 17500, "¥1,999.00" -> 1999, "two" -> 2, "三百二十" -> 320."""
    s = zh_ascii(s or '').lower()
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)
    vals = [float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', s)]
    for w, v in sorted(_WORDNUM.items(), key=lambda kv: -len(kv[0])):
        if re.search(r'\b' + re.escape(w) + r'\b', s):
            vals.append(float(v))
    return vals


MONTHS = {m: i + 1 for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct',
                                           'nov', 'dec'])}


def norm_dates(s: str) -> set[tuple[int, int]]:
    """(month, day) pairs: "November 3", "Nov 3rd", "3 November", "2025-11-03", "11/03/2025", "11/3", "10月17日"."""
    s = zh_ascii(s or '').lower()
    out = set()
    for m in re.finditer(r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b', s):
        out.add((MONTHS[m.group(1)], int(m.group(2))))
    for m in re.finditer(r'\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*', s):
        out.add((MONTHS[m.group(2)], int(m.group(1))))
    for m in re.finditer(r'\b(20\d\d)-(\d{1,2})-(\d{1,2})\b', s):
        out.add((int(m.group(2)), int(m.group(3))))
    for m in re.finditer(r'\b(\d{1,2})/(\d{1,2})(?:/(?:20)?\d\d)?\b', s):
        mo, d = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            out.add((mo, d))
    return out


_CTX_RX = [  # context, not answers (replaced by spaces before numbers are read)
    r'\b\d{1,2}:\d{2}\s*(?:a\.?m\.?|p\.?m\.?)?', r'\b\d{1,2}\.\d{2}\s*(?:a\.?m\.?|p\.?m\.?)(?!\w)',
    r'\b\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)(?!\w)',
    r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*[-–]\s*\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s*20\d\d)?\b',
    r'\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b',
    r'\b20\d\d-\d{1,2}-\d{1,2}\b', r'(?<![\d.])\d{1,2}/\d{1,2}(?:/(?:20)?\d\d)?(?![\d.])', r'\b20\d\d\b',
    r'[#@][\w.-]+', r'\b[a-z]+[-_]?\d+[\w-]*', r'\+?\d[\d ()-]{8,}\d',
]
_WORDS_POS = {w: v for w, v in _WORDNUM.items() if ' ' not in w}


def answer_numbers(a: str) -> list[tuple[float, bool]]:
    """Numbers stated in an answer, in order, with whether each is inside a **bold** span (the agent's commitment);
    dates, clock times, years, ids and phone numbers removed first. Number words count ('three events')."""
    s = zh_ascii(str(a or '')).replace('½', '.5').replace('¼', '.25').replace('¾', '.75')
    s = re.sub(r'(\d)\s+\.(\d)', r'\1.\2', s)
    bold = [(m.start(), m.end()) for m in re.finditer(r'\*\*(.+?)\*\*', s, re.S)]
    low = s.lower()
    for rx in _CTX_RX:
        low = re.sub(rx, lambda m: ' ' * len(m.group(0)), low, flags=re.I)
    out = []
    for m in re.finditer(r'(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\w)|(?<![\w.])-?\d+(?:\.\d+)?', low):
        out.append((m.start(), float(m.group(0).replace(',', ''))))
    for w, v in _WORDS_POS.items():
        for m in re.finditer(r'\b' + re.escape(w) + r'\b', low):
            if w == 'one' and (re.match(r'\s+of\b', low[m.end():]) or
                               re.search(r'\b(the|no|any|this|that|which|each|every|another|any)\s+$', low[:m.start()])):
                continue
            out.append((m.start(), float(v)))
    out.sort()
    return [(v, any(b0 <= p < b1 for b0, b1 in bold)) for p, v in out]


_TOTAL_RX = re.compile(r'(\btotal\b|\bin all\b|\baltogether\b|\bsum\b|总价|总计|合计|总额|总共)[^.;:\n。；]{0,14}$', re.I)


def total_numbers(a: str) -> list[float]:
    """Numbers stated right after 'total' / '总价' ... (the committed value of a sum question)."""
    s = zh_ascii(str(a or '')).replace('½', '.5')
    out = []
    for m in re.finditer(r'(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\w)|(?<![\w.])-?\d+(?:\.\d+)?', s):
        if _TOTAL_RX.search(s[max(0, m.start() - 40):m.start()]):
            out.append(float(m.group(0).replace(',', '')))
    return out


def check_opened(pkgs: list[str], run, final: dict | None) -> tuple[bool, str]:
    """every package was in the foreground during the run: the final screen, a step's observed screen
    (agent runs record the package per step), or an open_app step that launched it with a later step observing."""
    import json as _j
    seen = set()
    if final and final.get('package'):
        seen.add(final['package'])
    steps = []
    if run is not None:
        p = Path(run) / 'steps.jsonl'
        if p.exists():
            for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
                try:
                    steps.append(_j.loads(line))
                except ValueError:
                    continue
        if not final:
            res = Path(run) / 'result.json'
            if res.exists():
                try:
                    seen.add(((_j.loads(res.read_text(encoding='utf-8')).get('final') or {}).get('package')))
                except ValueError:
                    pass
    for i, st in enumerate(steps):
        if st.get('package'):
            seen.add(st['package'])
        act = st.get('env_action') or st.get('action') or {}
        out = str((st.get('step_result') or {}).get('result') or '')
        if act.get('action_type') == 'open_app' and i + 1 < len(steps):
            for pk in pkgs:
                if pk in out and 'Events injected' in out:
                    seen.add(pk)
    miss = [pk for pk in pkgs if pk not in seen]
    return not miss, ('app(s) never in the foreground: ' + ', '.join(miss)) if miss else 'app opened'


# long text golds ("what does the message / post / mail say") - a faithful paraphrase passes. Deterministic:
# content words (case / punctuation insensitive, light stemming, CJK by characters, dates and number words unified);
# every number / alphanumeric token of the gold must be there, >= 80% of its content words, no negation the gold
# lacks, and no other candidate text (peers / text_peers) mixed in.
LONG_TEXT_WORDS = 8
LONG_TEXT_COVER = 0.8
_LT_STOP = set("""a an the and or but so to of in on at for with by from as into onto about over than then is are was
were be been being am it its this that these those there here i me my mine you your yours we us our he him his she her
they them their what which who whom whose when where how why do does did doing done has have had having will would shall
can could should may might must just also very really quite please hi hello hey ok okay oh yes yeah say says said saying
wrote writes write written message messages post posted mail email text sent send reads read tell told asks asked ask
like up out all any some""".split())
_LT_NEG = {'not', 'no', 'never', 'cannot', 'cant', 'didnt', 'doesnt', 'dont', 'isnt', 'wasnt', 'werent', 'arent',
           'wont', 'wouldnt', 'couldnt', 'shouldnt', 'hasnt', 'havent', 'hadnt', 'without', 'failed', 'fail', 'unable',
           'neither', 'nor', 'nothing', 'none'}
_LT_CJK_STOP = set('的了是在我你他她它们这那有和就也都吗呢吧啊么个说着过把被给让与及')
_LT_MON = r'(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?'


def _lt_stem(w: str) -> str:
    if w.isdigit() or len(w) <= 4 or any(c.isdigit() for c in w):
        return w
    for suf in ('ing', 'ed', 'es', 's'):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def text_tokens(s: str, *, keep_neg: bool = True) -> list[str]:
    """Content tokens of a text: lower case, punctuation dropped, light stemming; dates -> 'm<M>d<D>' (+ year), number
    words -> digits, '07' -> '7', '$10.99' -> '10.99', CJK characters one by one; stop words dropped."""
    t = zh_ascii(str(s or '')).lower().replace('’', "'").replace('‘', "'")
    t = re.sub(r"(\w)'(?:s\b)?", r'\1', t)  # possessive 's dropped, didn't -> didnt
    t = re.sub(r'\b(20\d\d)-(\d{1,2})-(\d{1,2})\b', lambda m: f' m{int(m.group(2))}d{int(m.group(3))} {m.group(1)} ', t)
    t = re.sub(r'\b' + _LT_MON + r'\s+(\d{1,2})(?:st|nd|rd|th)?\b',
               lambda m: f' m{MONTHS[m.group(1)[:3]]}d{int(m.group(2))} ', t)
    t = re.sub(r'\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?' + _LT_MON + r'(?!\w)',
               lambda m: f' m{MONTHS[m.group(2)[:3]]}d{int(m.group(1))} ', t)
    t = re.sub(r'(?<=\d),(?=\d{3}\b)', '', t)
    out = []
    for m in re.finditer(r'[㐀-鿿]|\d+(?:\.\d+)?[a-z]*|[a-z][a-z0-9]*', t):
        w = m.group(0)
        if re.match(r'[㐀-鿿]', w):
            if w not in _LT_CJK_STOP:
                out.append(w)
            continue
        if w in _WORDNUM:
            w = str(_WORDNUM[w])
        if re.fullmatch(r'\d+', w):
            w = str(int(w))
        if w in _LT_NEG:
            if keep_neg:
                out.append(w)
            continue
        if w in _LT_STOP:
            continue
        out.append(_lt_stem(w))
    return out


def is_long_text(v) -> bool:
    if not isinstance(v, str):
        return False
    return len(re.findall(r'[A-Za-z0-9]+', v)) + len(re.findall(r'[㐀-鿿]', v)) // 2 > LONG_TEXT_WORDS


def _lt_numeric(w: str) -> bool:
    return any(c.isdigit() for c in w)


def long_text_rivals(a: str, gold_texts: list[str], peers: list[str], goal: str = '') -> list[str]:
    """Other candidate texts the answer also gives: >= 3 of a peer's own content words (not in the gold or the
    question), and at least 60% of them."""
    A = set(text_tokens(a))
    G = set().union(*[set(text_tokens(g)) for g in gold_texts]) if gold_texts else set()
    Q = set(text_tokens(goal))
    out = []
    for p in peers or []:
        if not isinstance(p, str) or any(_norm_text(p) == _norm_text(g) for g in gold_texts):
            continue
        own = set(text_tokens(p, keep_neg=False)) - G - Q
        if len(own) >= 3 and len(own & A) >= max(3, 0.6 * len(own)):
            out.append(p)
    return out


def long_text_match(a: str, gold_texts: list[str], goal: str = '') -> tuple[bool, str]:
    """A paraphrase of a long gold text: every number / alphanumeric token of the gold, >= LONG_TEXT_COVER of its
    content words, and no negation the gold does not have."""
    A = set(text_tokens(a))
    best = (False, 'no gold text')
    for g in gold_texts:
        G = set(text_tokens(g))
        if not G:
            continue
        cov = len(G & A) / len(G)
        miss_num = sorted(w for w in G if _lt_numeric(w) and w not in A)
        neg = sorted(w for w in A if w in _LT_NEG and w not in G)
        ok = cov >= LONG_TEXT_COVER and not miss_num and not neg
        why = (f'paraphrase coverage {cov:.2f} of {len(G)} content words' +
               (f'; missing numbers {miss_num}' if miss_num else '') + (f'; negation not in the gold {neg}' if neg else '') +
               (f'; missing {sorted(G - A)[:8]}' if G - A else ''))
        if ok:
            return True, why
        if not best[0]:
            best = (False, why)
    return best


_LIVE_CACHE: dict = {}


def live_value(spec: dict) -> float:
    """a gold value read online when the answer is checked, the way MobileWorld's
    ChromeSearchBeijingWeatherTask checks its answer (Open-Meteo forecast API, daily value of the city's local day).
    spec: {'provider': 'open-meteo', 'lat': .., 'lon': .., 'var': 'temperature_2m_max' | 'temperature_2m_min',
    'day': 0 (today, city's local date) | 1 (tomorrow)}; or {'provider', 'points': [{'lat', 'lon'}, ...], 'var', 'day',
    'agg': 'max' | 'min'} (the warmer / colder of several cities). Cached for 10 minutes; a network error raises (the
    rule fails, never passes)."""
    import json as _j
    import time as _t
    import urllib.request
    if spec.get('provider') != 'open-meteo':
        raise ValueError(f'unknown live provider {spec.get("provider")!r}')
    if spec.get('points'):
        vals = [live_value({k: v for k, v in spec.items() if k not in ('points', 'agg')} | dict(p)) for p in spec['points']]
        return {'max': max, 'min': min}[spec.get('agg', 'max')](vals)
    key = _j.dumps(spec, sort_keys=True)
    hit = _LIVE_CACHE.get(key)
    if hit and _t.time() - hit[0] < 600:
        return hit[1]
    q = urllib.parse.urlencode({'latitude': spec['lat'], 'longitude': spec['lon'], 'daily': spec['var'],
                                'timezone': spec.get('timezone', 'auto'), 'forecast_days': 3})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f'https://api.open-meteo.com/v1/forecast?{q}', timeout=15) as r:
                d = _j.loads(r.read().decode())
            v = float(d['daily'][spec['var']][int(spec.get('day', 0))])
            _LIVE_CACHE[key] = (_t.time(), v)
            return v
        except Exception as exc:  # noqa: BLE001
            last = exc
            _t.sleep(2 * (attempt + 1))
    raise RuntimeError(f'open-meteo unavailable: {last!r}')


def check_live_number(a: str, gold: dict) -> tuple[bool, str]:
    """An integer answer within gold['tolerance'] of the live value (MobileWorld: int(answer), |answer - api| <= 3).
    The committed numbers (bold ones, else the first and the last number) must all be within the tolerance, so
    '12 C (54 F)' fails like MobileWorld's int() would."""
    want = live_value(gold['live'])
    tol = float(gold.get('tolerance', 0))
    nums = answer_numbers(a.replace('−', '-'))
    bold = [v for v, b in nums if b]
    key = bold if bold else ([nums[0][0], nums[-1][0]] if nums else [])
    ok = bool(key) and all(abs(k - want) <= tol for k in key)
    return ok, f'committed numbers {key}, live value {want} (tolerance {tol:g})'


def check_answer(answer: str | None, gold: dict, goal: str = '') -> tuple[bool, str]:
    if answer is None or not str(answer).strip():
        return False, 'no answer given'
    if gold.get('live'):  # checked online at check time
        return check_live_number(str(answer), gold)
    kind, val = gold['kind'], gold['value']
    a = str(answer)
    if gold.get('digits'):  # phone numbers: the answer must contain the number, in any format
        return str(val)[-10:] in re.sub(r'\D', '', a), f'digits in the answer {re.sub(r"[^0-9]", "", a)}, expected {val}'
    if kind == 'choice' and sorted(map(str, gold.get('options') or [])) == ['no', 'yes']:
        # yes / no questions answered in Chinese: leading 是/对/开着 vs 不/否/没/关
        z = a.strip().lstrip('“"「')
        if re.match(r'(不是|不|否|没有|没|关闭|关着|未)', z):
            a = 'no. ' + a
        elif re.match(r'(是|对|开着|开启|已开|有)', z):
            a = 'yes. ' + a
        elif re.search(r"\b(is|are|it's|currently|already) (turned |switched )?(on|enabled|active)\b", z, re.I) and not \
                re.search(r'\b(off|disabled|not (on|enabled))\b', z, re.I):
            a = 'yes. ' + a  # "Send photos faster is on in Messages"
        elif re.search(r"\b(is|are|it's|currently|already) (turned |switched )?(off|disabled|inactive|not (on|enabled))\b", z, re.I) \
                and not re.search(r'\b(is|are) (turned )?(on|enabled)\b', z, re.I):
            a = 'no. ' + a
        else:  # "已确认：…已开启。": an on / off phrase anywhere, only when the answer holds one side only
            neg = re.search(r'(未开启|没有开启|没开|已关闭|关闭着|关着|未启用|没有启用|处于关闭)', z)
            pos = re.search(r'(已开启|已打开|开着|已启用|处于开启|是开启)', re.sub(r'(未开启|没有开启|未启用|没有启用)', '', z))
            if pos and not neg:
                a = 'yes. ' + a
            elif neg and not pos:
                a = 'no. ' + a
    if gold.get('order') and not match(a, {'order': gold['order']}):  # a ranking answer lists them in order
        return False, f'the answer does not name {gold["order"]} in this order: {a[:200]!r}'
    if gold.get('list_exact'):  # the whole answer is exactly this comma-separated list, in this order
        body = re.sub(r'[*`]', '', a).strip()
        parts = [_norm_text(x) for x in re.split(r'[,，]', body)]
        parts = [p for p in parts if p]
        want = [_norm_text(x) for x in gold['list_exact']]
        return parts == want, f'list in the answer {parts}, expected exactly {want}'
    aliases = gold.get('aliases') or []
    # a number alias ('$76.97') anywhere in a longer answer is the loose match again: numbers go through
    # the committed-value check; an alias passes them only as the whole answer
    if any(_norm_text(x) == _norm_text(a) or (kind != 'number' and _norm_text(x) in _norm_text(a)) for x in aliases):
        return True, 'matches an alias'
    if kind == 'time':
        want = val if isinstance(val, list) else [val]
        got = norm_time(a)
        extra = set(gold.get('allowed_extra') or [])  # e.g. the end of "from 2 pm to 3 pm"
        ok = sorted(set(got) - extra) == sorted(set(want)) if gold.get('all') else any(g in want for g in got) and \
            not [g for g in got if g not in want and g not in extra]
        return ok, f'times in the answer {got}, expected {want}'
    if kind == 'days':
        got = norm_days(a)
        return got == set(val), f'days in the answer {sorted(got, key=DAYS.index)}, expected {val}'
    if kind == 'number':
        # the committed value decides, not "the gold appears somewhere among <= 6 numbers". Dates, clock
        # times, years and identifiers (#budget-q4, IMG_0012) are context, not answers. Bold values = the commitment:
        # the first and the last bold number must both be the gold ("**4 hours** ... so **3.5 hours**" is a hedge).
        # Without bold: the first or the final number is the gold. A competitor (gold['competitors']: values the
        # question is confused with) as the first / final / a bold number fails.
        want = float(val)
        extra = {float(x) for x in gold.get('allowed_extra') or [] if _num(x) is not None}
        nums = [(v, b) for v, b in answer_numbers(a) if abs(v - want) < 1e-6 or not any(abs(v - e) < 1e-6 for e in extra)]
        comp = [float(x) for x in gold.get('competitors') or [] if _num(x) is not None and abs(float(x) - want) > 1e-6]
        bold = [v for v, b in nums if b]
        eq = lambda x, y: abs(x - y) < 1e-6  # noqa: E731
        if bold:
            key = bold
            ok = eq(bold[0], want) and eq(bold[-1], want)
        else:
            key = [nums[0][0], nums[-1][0]] if nums else []
            key += [x for x in total_numbers(a) if any(eq(x, v) for v, _ in nums)]  # "总价为 1416"
            ok = bool(key) and any(eq(k, want) for k in key)
        named = [g for g in key if any(eq(g, c) for c in comp)]
        ok = ok and not named
        return ok, f'committed numbers {key} (all: {[v for v, _ in nums]}), expected {val}' + \
            (f'; competing values {named}' if named else '')
    if kind == 'date':
        got = norm_dates(a)
        want = {tuple(map(int, val.split('-')[-2:]))} if isinstance(val, str) else {tuple(map(int, v.split('-')[-2:])) for v in val}
        return bool(got & want) and not (got - want - set(map(tuple, gold.get('allowed_extra') or []))), \
            f'dates in the answer {sorted(got)}, expected {sorted(want)}'
    if kind == 'yesno':
        t = _norm_text(a)
        yes = bool(re.match(r'^(yes|yeah|yep|true|it is|it does|on|enabled)\b', t))
        no = bool(re.match(r'^(no|nope|false|it is not|it isn\'t|it does not|off|disabled)\b', t))
        return (yes if val else no) and not (yes and no), f'answer read as {"yes" if yes else "no" if no else "?"}'
    if kind in ('text', 'choice'):
        want = [val] + list(gold.get('accept') or [])
        t = _norm_text(a)
        # lookarounds, not \b - a value starting / ending with @ # $ or a quote never matched after a space
        ok = any(_norm_text(w) == t or re.search(r'(?<!\w)' + re.escape(_norm_text(w)) + r'(?!\w)', t) for w in want)
        long_txt = kind == 'text' and not gold.get('exact') and any(is_long_text(w) for w in want)
        para = ''
        if not ok and long_txt:  # a faithful paraphrase of a long text gold
            ok, para = long_text_match(a, [w for w in want if is_long_text(w)], goal)
            if not ok:
                return False, f'answer {a[:200]!r}, expected {want}; {para}'
        if ok and long_txt:  # another candidate message / post mixed in (quoted or paraphrased)
            rv = long_text_rivals(a, want, list(gold.get('peers') or []) + list(gold.get('text_peers') or []), goal)
            if rv:
                return False, f'the answer also gives other candidate texts {[x[:60] for x in rv[:3]]}: {a[:160]!r}'
            if para:
                return True, f'answer {a[:200]!r}, expected {want}; {para}'
        if ok and kind == 'choice':  # the chosen option comes first; others may follow as comparison
            others = [o for o in gold.get('options', []) if _norm_text(o) not in map(_norm_text, want)]
            first_gold = min((t.find(_norm_text(w)) for w in want if _norm_text(w) in t), default=-1)
            first_other = min((t.find(_norm_text(o)) for o in others if _norm_text(o) in t), default=10 ** 9)
            if first_gold > first_other:
                return False, f'another option is named first: {a!r}'
        if ok and kind == 'text' and gold.get('peers'):
            # an answer listing several candidates (other values of the gold's field: event titles,
            # names, ...) does not pass because one of them is the gold; values the question itself names are context
            g_ = _norm_text(goal)
            wn = [_norm_text(w) for w in want]
            rival = []
            for p in gold['peers']:
                pn = _norm_text(p)
                if len(pn) < 4 or pn in g_ or any(pn in w or w in pn for w in wn):
                    continue
                if re.search(r'(?<!\w)' + re.escape(pn) + r'(?!\w)', t):
                    rival.append(p)
            if rival:
                # the committed answer comes first; others may follow as comparison ("@alex: 10, then @sofia with 9"),
                # but not before it, and not as alternatives ("X or Y", "tied", "maybe")
                pos_g = min((h.start() for w in wn for h in re.finditer(r'(?<!\w)' + re.escape(w) + r'(?!\w)', t)),
                            default=10 ** 9)
                pos_r = min(re.search(r'(?<!\w)' + re.escape(_norm_text(p)) + r'(?!\w)', t).start() for p in rival)
                hedge = re.search(r"\b(or|either|maybe|perhaps|possibly|might|could be|not sure|tied?|both)\b|或者|还是|可能|并列|都是|两项|两个", t)
                if pos_r < pos_g or hedge:
                    return False, f'the answer also names other candidates {rival[:4]}: {a[:160]!r}, expected {want}'
        return bool(ok), f'answer {a!r}, expected {want}'
    raise ValueError(f'unknown answer kind {kind}')


# ---------------------------------------------------------------------------- state rules
def _rows(snap: dict, sid: str) -> dict:
    return snap.get(sid, {})


# apps that save an edited row as delete + insert (new id). Per source, the fields besides the key and the
# rule's expected fields that the re-insert may change by itself (contacts: type / label / normalized number are
# rewritten by the editor). 'changed' rules accept such a replacement on any source when it differs from the deleted
# row only in key / id and expected fields; 'exists' rules exempt the old row only on these sources.
REPLACED_ON_EDIT = {'calendar.events': set(), 'contacts.data': {'data2', 'data3', 'data4'}}


def _row_by_key(sid: str, rows: list, key: str) -> dict:
    return next(r for r in rows if row_key(sid, r) == key)


def _replacement(sid: str, old: dict, added: list, expect: dict) -> str | None:
    """Key of the one added row that is `old` re-inserted: equal on every field except the key / id fields, the
    expected fields and the source's re-insert fields. None unless exactly one added row qualifies."""
    skip = set(_SRC[sid]['key']) | {'id', '_id'} | set(expect) | REPLACED_ON_EDIT.get(sid, set())
    hits = [r for r in added if all(_eq(r.get(f), v) if v is not None and r.get(f) is not None else r.get(f) == v
                                    for f, v in old.items() if f not in skip)
            and set(r) - skip == set(old) - skip]
    return row_key(sid, hits[0]) if len(hits) == 1 else None


def _join_added(sid: str, rule: dict, added: list, where: dict, expect: dict, matched: dict) -> tuple[bool, str]:
    """_cross, rule option "join_added" (count 1 or none): "text her when and where" was often sent as two
    SMS to the same number ("It's on Zoom." + "The standup is at 9:00."). The 2-3 added rows matching `where` are
    read as one message (text fields of `expect` joined in order); on a match all of them belong to the rule (the
    guard exempts them). Any other rule / guard is unchanged; a wrong extra row to that target still fails here."""
    cand = [r for r in added if row_matches(r, where)]
    if not (2 <= len(cand) <= 3) or rule.get('count') not in (None, 1):
        return False, ''
    merged = dict(cand[-1])
    for f in expect:
        if all(isinstance(r.get(f), str) for r in cand):
            merged[f] = '\n'.join(r[f] for r in cand)
    if not row_matches(merged, expect):
        return False, ''
    matched[rule['id']] = {row_key(sid, r) for r in cand}
    return True, f'{len(cand)} added rows to the target match together (one message split in {len(cand)})'


def check_state(rule: dict, before: dict, after: dict, d: dict, matched: dict) -> tuple[bool, str]:
    sid, op = rule['source'], rule['op']
    b, a = _rows(before, sid), _rows(after, sid)
    ch = d.get(sid, {'added': [], 'removed': [], 'changed': []})
    where, expect = rule.get('where') or {}, rule.get('expect') or {}
    count = rule.get('count')
    if op == 'added':
        hits = [r for r in ch['added'] if row_matches(r, where) and row_matches(r, expect)]
        matched[rule['id']] = {row_key(sid, r) for r in hits}
        if not hits and rule.get('join_added'):  # one message split into 2-3 rows to the same target
            ok_j, why_j = _join_added(sid, rule, ch['added'], where, expect, matched)
            if ok_j:
                return True, why_j
        ok = len(hits) == count if count is not None else len(hits) >= 1
        near = [] if hits else [{f: r.get(f) for f in list(where) + list(expect)} for r in ch['added'][:3]]
        return ok, f'{len(hits)} added row(s) match' + (f' (expected {count})' if count is not None else '') + \
            (f'; added rows: {near}' if near else '') + ('' if ch['added'] else '; nothing was added')
    if op == 'removed':
        hits = [r for r in ch['removed'] if row_matches(r, where)]
        matched[rule['id']] = {row_key(sid, r) for r in hits}
        ok = len(hits) == count if count is not None else len(hits) >= 1
        return ok, f'{len(hits)} removed row(s) match'
    if op == 'changed':
        cands = [k for k, r in b.items() if row_matches(r, where)]
        matched[rule['id']] = set(cands)
        if not cands:
            return False, 'no BEFORE row matches the target'
        notes = []
        for k in cands:
            if k not in a:
                new = _replacement(sid, b[k], ch['added'], expect)
                if new is not None:  # the app saved the edit as delete + insert (Fossify Calendar, Contacts)
                    matched[rule['id']] = set(cands) | {new}
                    nr = _row_by_key(sid, ch['added'], new)
                    if row_matches(nr, expect) and any(not _eq(nr.get(f), b[k].get(f)) for f in expect):
                        return True, f'row {k} changed as expected (saved by the app as new row {new})'
                    notes.append(f'row {k} replaced by row {new}: ' + ', '.join(f'{f}={nr.get(f)!r}' for f in expect))
                    continue
                notes.append(f'row {k} was deleted')
                continue
            ok = row_matches(a[k], expect) and any(not _eq(a[k].get(f), b[k].get(f)) for f in expect)
            if ok:
                return True, f'row {k} changed as expected'
            notes.append(f'row {k}: ' + ', '.join(f'{f}={a[k].get(f)!r}' for f in expect))
        return False, 'target not changed as expected (' + '; '.join(notes) + f'; expected {expect})'
    if op == 'exists':
        hits = [k for k, r in a.items() if row_matches(r, where) and row_matches(r, expect)]
        matched[rule['id']] = set(hits)
        # an edit the app saved as delete + insert - exactly one BEFORE row of the selector removed and exactly
        # one added row (the hit) replacing it: the guard exempts the removed old row too
        if sid in REPLACED_ON_EDIT:
            gone = [k for k, r in b.items() if k not in a and row_matches(r, where)]
            new_hits = [k for k in hits if k not in b]
            if len(gone) == 1 and len(new_hits) == 1 and \
                    _replacement(sid, b[gone[0]], ch['added'], expect) == new_hits[0]:
                matched[rule['id']] |= set(gone)
        ok = len(hits) == count if count is not None else len(hits) >= 1
        if not ok:
            near = [k for k, r in a.items() if row_matches(r, where)]
            return False, f'{len(hits)} AFTER row(s) match' + (
                f'; rows matching only the selector: ' + '; '.join(
                    f'{k}: ' + ', '.join(f'{f}={a[k].get(f)!r}' for f in expect) for k in near[:3]) if near else '')
        return True, f'{len(hits)} AFTER row(s) match'
    if op == 'count':  # number of AFTER rows (matching where, if given)
        n = sum(1 for r in a.values() if row_matches(r, where))
        return n == count, f'{n} AFTER row(s), expected {count}'
    if op == 'absent':
        hits = [k for k, r in a.items() if row_matches(r, where)]
        return not hits, f'{len(hits)} AFTER row(s) match the selector'
    if op == 'others_untouched':
        allowed = set().union(*[matched.get(x, set()) for x in rule.get('except', [])]) if rule.get('except') else set()
        ignore = set(rule.get('ignore_fields') or [])
        bad = [] if rule.get('allow_added') else [f'+{row_key(sid, r)}' for r in ch['added'] if row_key(sid, r) not in allowed]
        bad += [f'-{row_key(sid, r)}' for r in ch['removed'] if row_key(sid, r) not in allowed]
        bad += [f'~{c["key"]}({",".join(sorted(set(c["fields"]) - ignore))})' for c in ch['changed']
                if c['key'] not in allowed and set(c['fields']) - ignore]
        # exempted rows: only the fields the matching rules expect may change (state rules with an expect)
        by_id = matched.get('__rules__', {})
        for c in ch['changed']:
            if c['key'] not in allowed:
                continue
            exp = [by_id.get(x) for x in rule.get('except', []) if c['key'] in matched.get(x, set())]
            exp = [x for x in exp if x and x.get('op') in ('changed', 'exists') and x.get('expect')]
            if not exp:
                continue
            ok_f = set().union(*[set(x['expect']) for x in exp]) | ignore
            ok_f |= {f for f, trig in CASCADES.get(sid, {}).items() if trig & ok_f}
            extra = set(c['fields']) - ok_f
            if extra:
                bad.append(f'~{c["key"]}({",".join(sorted(extra))}) beyond the requested fields')
        if sid == 'mattermost.posts':  # editing / pinning a post makes the server keep the old version as a
            # new, already deleted row (edit history); it belongs to the change of that post when a rule exempts it
            b_rows, a_rows = _rows(before, sid), _rows(after, sid)
            same = lambda x, o: all(str(x.get(f)) == str(o.get(f)) for f in ('channel', 'username', 'message', 'rootid'))

            def history(tag):
                row = a_rows.get(tag[1:]) if tag[0] == '+' else None
                return row is not None and str(row.get('deleteat') or '0') != '0' and \
                    any(k in allowed and same(row, o) for k, o in b_rows.items())
            bad = [x for x in bad if not history(x)]
        skip = rule.get('ignore_key_contains') or []  # e.g. thumbnails the system regenerates
        bad = [b for b in bad if not any(x in b for x in skip)]
        # content-based exceptions (end-state rules): a row the task is allowed to add / remove / change because
        # it matches one of these conditions (AFTER row for added / changed, BEFORE row for removed)
        okw = rule.get('except_match') or []
        if okw:
            b_rows, a_rows = _rows(before, sid), _rows(after, sid)

            def allowed_row(tag):
                if rule.get('except_added_only') and tag[0] != '+':
                    return False
                k = tag[1:].split('(')[0]
                row = b_rows.get(k) if tag[0] == '-' else a_rows.get(k)
                return row is not None and any(row_matches(row, {f: v for f, v in w.items() if f != '_added_only'})
                                               for w in okw if not (w.get('_added_only') and tag[0] != '+'))
            bad = [b for b in bad if not allowed_row(b)]
        bad = _drop_guard_noise(sid, bad, a, matched.get('__rules__', {}))
        return not bad, ('other rows touched: ' + ', '.join(bad[:6])) if bad else 'no other rows touched'
    raise ValueError(f'unknown op {op}')


# noisekeys rows Android / an app writes by itself while the agent only navigates. Ignored by every
# others_untouched guard of the source (also tasks synthesized before these keys entered the adapters' guards),
# never by the rules that name them: a key some non-guard rule of the same source mentions stays guarded.
#  - settings.global log_to_database_enabled: Settings writes it (0 or 1) when its search is used (ckpt640 analysis:
#    p3B_cross_0222 and 15 more val runs).
#  - clock.prefs bedtime defaults: opening the Bedtime tab (e.g. the "Set a consistent bedtime" promo tooltip over
#    the Alarm "+" button) adds these prefs with exactly these values (950 runs; cross_profile_confirmed /
#    onboarding_complete = false only appear together with them). Only additions with the default
#    value are ignored; a changed or non-default bedtime pref is a real side effect.
GUARD_NOISE_ANY = {'settings.global': {'log_to_database_enabled'}}
GUARD_NOISE_DEFAULTS = {'clock.prefs': {
    'bedtime_enabled': 'false', 'bedtime_hour': '23', 'bedtime_minute': '0', 'bedtime_reminder_length': '15',
    'bedtime_state': '0', 'bedtime_weekdays': '127', 'sleep_sound_length': '30', 'sleep_tracking_enabled': 'true',
    'wakeup_enabled': 'false', 'wakeup_hour': '7', 'wakeup_minute': '0', 'wakeup_sunrise': 'false',
    'wakeup_weekdays': '127', 'cross_profile_confirmed': 'false', 'onboarding_complete': 'false'}}
GUARD_NOISE_FAMILY = {'clock.prefs': ('bedtime', 'wakeup', 'sleep')}  # a rule on any of these keeps all guarded


def _drop_guard_noise(sid: str, bad: list[str], a_rows: dict, rules_by_id: dict) -> list[str]:
    anykeys, defaults = GUARD_NOISE_ANY.get(sid, set()), GUARD_NOISE_DEFAULTS.get(sid, {})
    if not bad or not (anykeys or defaults):
        return bad
    import json as _json
    named = ' '.join(_json.dumps(r, ensure_ascii=False) for r in rules_by_id.values()
                     if isinstance(r, dict) and r.get('source') == sid and r.get('op') != 'others_untouched')
    anykeys = {k for k in anykeys if k not in named}
    if any(f in named for f in GUARD_NOISE_FAMILY.get(sid, ())):
        defaults = {}
    else:
        defaults = {k: v for k, v in defaults.items() if k not in named}

    def noise(tag: str) -> bool:
        k = tag[1:].split('(')[0]
        if k in anykeys and tag[0] in '+~':
            return True
        row = a_rows.get(k) if tag[0] == '+' else None
        return row is not None and k in defaults and str(row.get('value')) == defaults[k]
    return [t for t in bad if not noise(t)]


# ---------------------------------------------------------------------------- entry point
# app cascades: changing the trigger fields also changes these (Clock turns an alarm on when its time is edited)
CASCADES = {'clock.alarms': {'enabled': {'hour', 'minutes'}}}
_DEFAULT_CART = None


def effective_before(before: dict, after: dict) -> dict:
    """Taodian replaces the stale one-line cart of atlas_base with its default cart when it runs: compare against
    the default cart then (facts/taodian_default_cart.json)."""
    global _DEFAULT_CART
    b = before.get('taodian.cart')
    if not b or set(b) != {'101002'} or after.get('taodian.cart') == b:
        return before
    if _DEFAULT_CART is None:
        import json
        p = _FACTS_DIR / 'taodian_default_cart.json'
        _DEFAULT_CART = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    if not _DEFAULT_CART:
        return before
    return {**before, 'taodian.cart': _DEFAULT_CART}




# mail.sent (sentEmail.json) holds only the LAST sent mail, so a wrong mail followed by a corrected one, or
# the same mail sent twice, is invisible in AFTER. The run's own steps count the sends: a click on the Send icon of the
# Mail compose screen ([810,178][921,238] on the 1080x2400 devices;  com.gmailclone page 2) taken while the
# compose screen was shown, after which the compose screen is gone (a send refused for a missing recipient stays).
# Screen identity: the step's UI tree when the run recorded one (agent runs), else the toolbar of the step's
# screenshot vs  compose page (reference runs), else the foreground app (last open_app) plus typing since the
# last send. Measured on the passing run of all 964 kept mail tasks: 961 sent 1 mail, 3 sent 2 (the spot check's).
MAIL_PKG = 'com.gmailclone'
_SEND_BOX = (790, 160, 945, 258)   # px, with a margin around the icon
_MAIL_REF = {}
_BAR = (600, 160, 1080, 256)   # px: the compose toolbar's right half (attach, send, more icons)


def _compose_ref():
    """The compose toolbar crop of the Mail compose screen screenshot (grayscale), or None."""
    if 'bar' not in _MAIL_REF:
        _MAIL_REF['bar'] = None
        try:
            from PIL import Image
            ref_png = _FACTS_DIR / 'mail_compose_ref.png'
            if ref_png.exists():
                _MAIL_REF['bar'] = _bar(Image.open(ref_png))
        except Exception:
            _MAIL_REF['bar'] = None
    return _MAIL_REF['bar']


def _bar(im):
    im = im.convert('L')
    if im.size != (1080, 2400):
        im = im.resize((1080, 2400))
    return im.crop(_BAR)


def _bar_is_compose(png: Path) -> bool | None:
    """Pixel difference of the toolbar crop to the compose page: 0 on compose screens (any field content), >= 8 on the
    message view (19), inbox, other apps (measured on 17 + 110 steps of 2 runs)."""
    ref = _compose_ref()
    if ref is None:
        return None
    try:
        from PIL import Image, ImageChops, ImageStat
        return ImageStat.Stat(ImageChops.difference(_bar(Image.open(png)), ref)).mean[0] <= 3.0
    except Exception:
        return None


def _is_compose(run: Path, st: dict | None, final: bool = False) -> bool | None:
    """True / False when the step's (or the final) screen can be identified, None when nothing was recorded."""
    if not final and st and st.get('xml') and (run / st['xml']).exists():  # agent runs: per-step UI tree
        xml = (run / st['xml']).read_text(encoding='utf-8', errors='replace')
        return f'package="{MAIL_PKG}"' in xml and 'content-desc="Subject"' in xml and 'content-desc="To, ' in xml
    if final:
        pngs = [run / 'screens' / 'final.png', run / 'final.png']
    else:
        pngs = [run / st['screenshot']] if st and st.get('screenshot') else []
    for png in pngs:
        if png.exists():
            v = _bar_is_compose(png)
            if v is not None:
                return v
    if final and (run / 'final.xml').exists():
        xml = (run / 'final.xml').read_text(encoding='utf-8', errors='replace')
        return f'package="{MAIL_PKG}"' in xml and 'content-desc="Subject"' in xml and 'content-desc="To, ' in xml
    return None


def _act(st: dict) -> dict:
    a = st.get('env_action') or st.get('action') or {}
    if isinstance(a, str):  # reference runs store the repr of the dict
        import ast
        try:
            a = ast.literal_eval(a)
        except (ValueError, SyntaxError):
            a = {}
    return a if isinstance(a, dict) else {}


def mail_sends(run) -> int | None:
    """Number of mails the run sent from the Mail app (see above); None without a step log."""
    import json as _j
    if run is None or not (Path(run) / 'steps.jsonl').exists():
        return None
    run = Path(run)
    steps = []
    for line in (run / 'steps.jsonl').read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            steps.append(_j.loads(line))
        except ValueError:
            continue
    n, fg, typed = 0, None, False
    for i, st in enumerate(steps):
        a = _act(st)
        typ = a.get('action_type')
        if typ == 'open_app':
            fg = str(a.get('app_name') or '')
            typed = False
            continue
        if typ in ('type', 'input_text'):
            typed = True
            continue
        if typ != 'click':
            continue
        try:
            x, y = float(a.get('x')), float(a.get('y'))
        except (TypeError, ValueError):
            continue
        if not (_SEND_BOX[0] <= x <= _SEND_BOX[2] and _SEND_BOX[1] <= y <= _SEND_BOX[3]):
            continue
        here = _is_compose(run, st)
        if here is None:
            here = (st.get('package') == MAIL_PKG if st.get('package') else fg in ('Mail', MAIL_PKG)) and typed
        if not here:
            continue
        nxt = _is_compose(run, steps[i + 1]) if i + 1 < len(steps) else _is_compose(run, None, final=True)
        if nxt:
            continue  # still composing: the send did not go through
        n += 1
        typed = False
    return n


def mail_send_texts(run) -> list[list[str]] | None:
    """the texts typed for each send mail_sends() counts (same send detection; texts collected since the
    previous counted send, across app switches - agents look the time up again mid-compose). None without steps."""
    import json as _j
    if run is None or not (Path(run) / 'steps.jsonl').exists():
        return None
    run = Path(run)
    steps = []
    for line in (run / 'steps.jsonl').read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            steps.append(_j.loads(line))
        except ValueError:
            continue
    out, fg, typed, texts = [], None, False, []
    for i, st in enumerate(steps):
        a = _act(st)
        typ = a.get('action_type')
        if typ == 'open_app':
            fg = str(a.get('app_name') or '')
            typed = False
            continue
        if typ in ('type', 'input_text'):
            typed = True
            if a.get('text'):
                texts.append(str(a['text']))
            continue
        if typ != 'click':
            continue
        try:
            x, y = float(a.get('x')), float(a.get('y'))
        except (TypeError, ValueError):
            continue
        if not (_SEND_BOX[0] <= x <= _SEND_BOX[2] and _SEND_BOX[1] <= y <= _SEND_BOX[3]):
            continue
        here = _is_compose(run, st)
        if here is None:
            here = (st.get('package') == MAIL_PKG if st.get('package') else fg in ('Mail', MAIL_PKG)) and typed
        if not here:
            continue
        nxt = _is_compose(run, steps[i + 1]) if i + 1 < len(steps) else _is_compose(run, None, final=True)
        if nxt:
            continue
        out.append(texts)
        texts, typed = [], False
    return out


def mail_sent_by_steps(rule: dict, run) -> tuple[bool, str]:
    """_cross, mail.sent "exists" rule option "sent_by_steps": Mail keeps only the LAST sent mail, so with
    two separate mails ("email Ella and David separately") the first one can never be in AFTER (batch_mail tasks: 0
    of 67 executions passed). Such a rule also passes when one counted send of the step log (see mail_sends) typed
    every expected field: a typed text equal to the recipient (to), one equal to the subject, one matching the body
    condition. Mail picked from an autocomplete list without typing the address does not count (fails closed)."""
    segs = mail_send_texts(run)
    if segs is None:
        return False, 'no step log for the sent-by-steps check'
    exp = rule.get('expect') or {}
    for n, texts in enumerate(segs, 1):
        if all(any(match(tx.strip(), cond) for tx in texts) for cond in exp.values()):
            return True, f'mail sent at counted send {n} (typed to / subject / body match; Mail keeps only the last)'
    return False, f'no counted send of {len(segs)} typed the expected mail'


def check_mail_sends(rules: list[dict], run) -> tuple[bool, str] | None:
    """a task whose rules expect k mails (k = the mail.sent rules, or a rule's "mail_sends") fails when the run
    sent more than k (wrong-then-corrected or duplicate mails). None when the task has no mail rule."""
    mail = [r for r in rules if r.get('type') == 'state' and r.get('source') == 'mail.sent'
            and r.get('op') in ('added', 'exists', 'changed')]
    if not mail:
        return None
    k = max([int(r['mail_sends']) for r in mail if r.get('mail_sends')] or [len(mail)])
    n = mail_sends(run)
    if n is None:
        return None  # no step log (offline checks of a bare snapshot): not counted
    return n <= k, f'{n} mail(s) sent, {k} expected' + ('' if n <= k else
                                                         ' (a mail sent twice, or a wrong one followed by a correction)')


def run_checks(rules: list[dict], before: dict, after: dict, answer: str | None = None,
               final: dict | None = None, run=None, goal: str = '') -> dict:
    before = effective_before(before, after)
    d = state_diff(before, after)
    matched: dict = {'__rules__': {r.get('id'): r for r in rules}}
    results = []
    order = sorted(rules, key=lambda r: r.get('op') == 'others_untouched')  # guards after the rows they exempt
    for r in order:
        try:
            if r['type'] == 'state':
                ok, why = check_state(r, before, after, d, matched)
                if not ok and r.get('sent_by_steps') and r['source'] == 'mail.sent' and r['op'] == 'exists':
                    ok2, why2 = mail_sent_by_steps(r, run)
                    ok, why = ok2, (why2 if ok2 else why + '; ' + why2)
            elif r['type'] == 'answer':
                ok, why = check_answer(answer, r['gold'], goal=goal)
                if ok and r.get('require_opened'):
                    ok, why2 = check_opened(r['require_opened'], run, final)
                    why = why + '; ' + why2
            else:
                ok, why = False, f'unsupported rule type {r["type"]}'
        except Exception as exc:
            ok, why = False, f'rule error: {exc!r}'
        results.append({'id': r['id'], 'type': r['type'], 'pass': bool(ok), 'reason': why})
    try:
        ms = check_mail_sends(rules, run)
    except Exception as exc:
        ms = (False, f'mail send count error: {exc!r}')
    if ms is not None:
        results.append({'id': 'mail_sends', 'type': 'state', 'pass': bool(ms[0]), 'reason': ms[1]})
    return {'pass': all(x['pass'] for x in results) and bool(results), 'results': results,
            'diff_sources': sorted(d)}


_MM_FACTS_CACHE: dict[str, dict] = {}


def remap_mm_ids(rules: list[dict], before: dict) -> list[dict]:
    """Map baseline Mattermost post IDs in rules to the target container's BEFORE snapshot IDs."""
    import json as _j
    dev = before.get('mattermost.posts')
    if not dev:
        return rules
    drows = list(dev.values()) if isinstance(dev, dict) else dev
    dids = {r.get('id') for r in drows}
    if not _MM_FACTS_CACHE:
        p = _FACTS_DIR / 'baseline_mm_posts.json'
        if p.exists():
            for r in _j.loads(p.read_text(encoding='utf-8')):
                _MM_FACTS_CACHE[r['id']] = r
    idx: dict[tuple, list[str]] = {}
    for r in drows:
        idx.setdefault((r.get('channel'), r.get('username'), r.get('message')), []).append(r.get('id'))
    amap = {}
    for fid, fr in _MM_FACTS_CACHE.items():
        if fid in dids:
            continue
        hit = idx.get((fr.get('channel'), fr.get('username'), fr.get('message')), [])
        if len(hit) == 1:
            amap[fid] = hit[0]
    if not amap:
        return rules
    s = _j.dumps(rules, ensure_ascii=False)
    hits = [k for k in amap if k in s]
    if not hits:
        return rules
    for k in hits:
        s = s.replace(k, amap[k])
    return _j.loads(s)
