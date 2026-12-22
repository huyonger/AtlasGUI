"""Snapshot and diff of app state, driven by catalog.json.

One snapshot = one SSH round trip: the device part (sqlite copies, content queries, files, settings,
JSON files) runs as a single `adb shell` script, the container part (Postgres of Mastodon / Mattermost,
Taodian callback files) as a single `bash` script; each source's output sits between markers.

    from atlasgui.verify.state import Device, snapshot, diff
    dev = Device(vm='127.0.0.1', container='mobile_world_env_5')
    before = snapshot(dev, apps=['Calendar'])
    ...
    changes = diff(before, snapshot(dev, apps=['Calendar']))
"""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

CATALOG = json.loads((Path(__file__).with_name('catalog.json')).read_text(encoding='utf-8'))['sources']
SSH_KEY = os.path.expanduser(os.environ.get('ATLAS_SSH_KEY', '~/.ssh/id_ed25519'))
MARK = '@@ATLAS@@'
TMP = '/data/local/tmp/atlas_state'


class Device:
    """A MobileWorld container on a VM. vm=None runs the docker commands locally (on the VM itself)."""

    def __init__(self, vm: str | None, container: str, user: str = 'ubuntu'):
        self.vm, self.container, self.user = vm, container, user

    def run_script(self, script: str, timeout: int = 300) -> str:
        if self.vm:
            cmd = ['ssh', '-i', SSH_KEY, '-o', 'ConnectTimeout=20', f'{self.user}@{self.vm}', 'bash -s']
        else:
            cmd = ['bash', '-s']
        # bytes, not text: on Windows text mode would turn the script's \n into \r\n
        r = subprocess.run(cmd, input=script.encode('utf-8'), capture_output=True, timeout=timeout)
        out = r.stdout.decode('utf-8', errors='replace').replace('\r\n', '\n')
        if r.returncode != 0 and MARK not in out:
            raise RuntimeError(f'state script failed ({r.returncode}): {r.stderr.decode(errors="replace")[-500:]}')
        return out


def sources(apps=None, ids=None) -> list[dict]:
    out = []
    for s in CATALOG:
        if apps and s['app'] not in apps:
            continue
        if ids and s['id'] not in ids:
            continue
        out.append(s)
    return out


# ---------------------------------------------------------------------------- scripts
def _device_cmd(s: dict) -> str | None:
    k = s['kind']
    q = shlex.quote
    if k == 'sqlite':
        p = s['path']
        return (f'rm -f {TMP}.db*; cp {q(p)} {TMP}.db 2>/dev/null && '
                f'{{ cp {q(p + "-wal")} {TMP}.db-wal 2>/dev/null; cp {q(p + "-shm")} {TMP}.db-shm 2>/dev/null; '
                f'sqlite3 -json {TMP}.db {q(s["query"])}; }}; rm -f {TMP}.db*')
    if k == 'content':
        return f'content query --uri {q(s["uri"])} --projection {q(":".join(s["projection"]))}'
    if k == 'files':
        excl = f" -not -path {q('*' + s['exclude'] + '*')}" if s.get('exclude') else ''
        return ' '.join(f'[ -d {q(d)} ] && find {q(d)} -type f{excl} -exec stat -c "%n|%s|%Y" {{}} + ;' for d in s['dirs']) + ' true'
    if k in ('json_file', 'shared_prefs', 'chrome_bookmarks'):
        return f'cat {q(s["path"])} 2>/dev/null'
    if k == 'settings':
        return f'settings list {s["namespace"]}'
    if k == 'url_strings':
        return f"cat {q(s['path'])} 2>/dev/null | grep -a -o -E 'https?://[A-Za-z0-9._~:/?#@!$&()*+,;=%-]+'"
    return None


def _container_cmd(s: dict) -> str | None:
    q = shlex.quote
    if s['kind'] == 'psql':
        sql = f"select coalesce(json_agg(t), '[]'::json) from ({s['query']}) t"
        return f'docker exec {s["container"]} psql -U {s["user"]} -d {s["db"]} -tA -c {q(sql)}'
    if s['kind'] == 'container_json_files':
        return (f'for f in {s["glob"]}; do [ -f "$f" ] || continue; echo "@@FILE $f"; cat "$f"; echo; done')
    return None


def build_script(dev: Device, srcs: list[dict]) -> str:
    dparts, cparts = [], []
    for s in srcs:
        c = _device_cmd(s)
        if c is not None:
            dparts.append(f'echo "{MARK} {s["id"]}"; {c}; echo; echo "{MARK} end"')
        c = _container_cmd(s)
        if c is not None:
            cparts.append(f'echo "{MARK} {s["id"]}"; {c}; echo; echo "{MARK} end"')
    C = shlex.quote(dev.container)
    out = ['set +e']
    if dparts:
        b64 = base64.b64encode(('\n'.join(dparts) + '\n').encode()).decode()
        out.append(f'echo {b64} | base64 -d | sudo docker exec -i {C} adb -s emulator-5554 shell')
    if cparts:
        b64 = base64.b64encode(('\n'.join(cparts) + '\n').encode()).decode()
        out.append(f'echo {b64} | base64 -d | sudo docker exec -i {C} bash -s')
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------------------- parsing
_ROW = re.compile(r'^Row: \d+ ')


def _parse_content(text: str, projection: list[str]) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if not _ROW.match(line):
            if rows and line.strip() and not line.startswith('No result'):
                last = rows[-1]  # a value with a newline continues on the next line
                k = last.get('_cont') or projection[-1]
                last[k] = (last.get(k) or '') + '\n' + line
            continue
        body = _ROW.sub('', line)
        row, cur = {}, None
        # split on ", key=" for the projection keys, in order (values may contain ", ")
        pos = 0
        for i, key in enumerate(projection):
            start = body.find(f'{key}=', pos) if i == 0 else body.find(f', {key}=', pos)
            if start < 0:
                continue
            vstart = start + (len(key) + 1 if i == 0 else len(key) + 3)
            nxt = len(body)
            for k2 in projection[i + 1:]:
                j = body.find(f', {k2}=', vstart)
                if j >= 0:
                    nxt = j
                    break
            v = body[vstart:nxt]
            row[key] = None if v == 'NULL' else v
            pos = nxt
            cur = key
        row['_cont'] = cur
        rows.append(row)
    for r in rows:
        r.pop('_cont', None)
    return rows


def _parse_prefs(text: str) -> list[dict]:
    import xml.etree.ElementTree as ET
    if not text.strip():
        return []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        # Chrome's prefs hold '&#0;' character references (invalid in XML 1.0); drop them and retry
        try:
            root = ET.fromstring(re.sub(r'&#0*;|&#x0*;', '', text))
        except ET.ParseError:
            return []
    out = []
    for el in root:
        name = el.get('name')
        if name is None:
            continue
        val = el.get('value') if el.get('value') is not None else (el.text or '')
        if el.tag == 'set':
            val = sorted(x.text or '' for x in el)
        out.append({'name': name, 'type': el.tag, 'value': val})
    return out


def _flatten_bookmarks(node: dict, folder: str, out: list) -> None:
    for ch in node.get('children', []):
        if ch.get('type') == 'url':
            out.append({'id': ch.get('id'), 'name': ch.get('name'), 'url': ch.get('url'), 'folder': folder})
        else:
            _flatten_bookmarks(ch, ch.get('name', folder), out)


def parse_source(s: dict, text: str) -> list[dict]:
    k = s['kind']
    t = text.strip()
    if k in ('sqlite', 'psql'):
        rows = json.loads(t) if t.startswith('[') else []
        ex = s.get('explode')
        if not ex:
            return rows
        out = []  # one JSON column holding a list -> one row per list item
        for r in rows:
            try:
                data = json.loads(r.get(ex['field']) or 'null')
            except json.JSONDecodeError:
                continue
            for step in ex.get('json_path', []):
                data = (data or {}).get(step)
            for item in data or []:
                out.append(item if isinstance(item, dict) else {'value': item})
        return out
    if k == 'content':
        return _parse_content(text, s['projection'])
    if k == 'files':
        out = []
        for line in t.splitlines():
            parts = line.rsplit('|', 2)
            if len(parts) == 3:
                out.append({'path': parts[0], 'size': int(parts[1]), 'mtime': int(parts[2])})
        return out
    if k == 'json_file':
        if not t:
            return []
        try:
            data = json.loads(t)
        except json.JSONDecodeError:
            return [{'_index': 0, 'raw': t[:2000]}]
        items = data if isinstance(data, list) else [data]
        return [{'_index': i, **(x if isinstance(x, dict) else {'value': x})} for i, x in enumerate(items)]
    if k == 'shared_prefs':
        return _parse_prefs(text)
    if k == 'chrome_bookmarks':
        if not t:
            return []
        out: list = []
        for name, root in json.loads(t).get('roots', {}).items():
            if isinstance(root, dict):
                _flatten_bookmarks(root, root.get('name', name), out)
        return out
    if k == 'settings':
        out = []
        for line in t.splitlines():
            if '=' in line:
                n, v = line.split('=', 1)
                out.append({'name': n, 'value': v})
        return out
    if k == 'url_strings':
        return [{'url': u} for u in dict.fromkeys(x.strip() for x in t.splitlines() if x.strip())]
    if k == 'container_json_files':
        out = []
        for chunk in text.split('@@FILE ')[1:]:
            path, _, body = chunk.partition('\n')
            try:
                data = json.loads(body.strip())
            except json.JSONDecodeError:
                data = {'raw': body.strip()[:2000]}
            out.append({'path': path.strip(), 'data': data})
        return out
    raise ValueError(f'unknown kind {k}')


def _key(s: dict, row: dict) -> str:
    return '|'.join(str(row.get(k)) for k in s['key'])


# ---------------------------------------------------------------------------- API
def snapshot(dev: Device, apps=None, ids=None) -> dict:
    """{source_id: {key: row}} for the chosen sources."""
    srcs = sources(apps, ids)
    out_text = dev.run_script(build_script(dev, srcs))
    chunks: dict[str, str] = {}
    cur, buf = None, []
    for line in out_text.splitlines():
        if line.startswith(MARK):
            tag = line[len(MARK):].strip()
            if tag == 'end':
                if cur is not None:
                    chunks[cur] = '\n'.join(buf)
                cur, buf = None, []
            else:
                cur, buf = tag, []
            continue
        if cur is not None:
            buf.append(line)
    snap = {}
    for s in srcs:
        rows = parse_source(s, chunks.get(s['id'], ''))
        snap[s['id']] = {_key(s, r): r for r in rows}
    return snap


def diff(before: dict, after: dict) -> dict:
    """{source_id: {'added': [...], 'removed': [...], 'changed': [{'key', 'fields': {f: [old, new]}}]}}"""
    out = {}
    for sid in sorted(set(before) | set(after)):
        b, a = before.get(sid, {}), after.get(sid, {})
        added = [a[k] for k in a if k not in b]
        removed = [b[k] for k in b if k not in a]
        changed = []
        for k in a:
            if k in b and a[k] != b[k]:
                fields = {f: [b[k].get(f), a[k].get(f)] for f in set(a[k]) | set(b[k]) if a[k].get(f) != b[k].get(f)}
                changed.append({'key': k, 'fields': fields})
        if added or removed or changed:
            out[sid] = {'added': added, 'removed': removed, 'changed': changed}
    return out
