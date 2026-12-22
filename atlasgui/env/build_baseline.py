"""Build the atlas_base baseline inside one MobileWorld container (run with the container's own Python).

    docker cp build_baseline.py <container>:/tmp/atlas_build_baseline.py
    docker exec <container> /app/service/.venv/bin/python3 /tmp/atlas_build_baseline.py [--tasks A,B,...]

One fixed state for every generated task: MobileWorld's init_state plus the data that the official tasks
inject, all at once. The data comes from the official tasks' own initialize_task_hook, run one after the
other on the same device, with the steps that would make them overwrite each other intercepted:

  * Backends: Mattermost is restored from MobileWorld's backup once; the hooks' backend (re)starts are
    skipped, so every task's channels and posts accumulate. Mastodon gets no task data and is untouched.
  * File removals (`shell rm`, e.g. "rm -rf Download/*" in the invoice tasks) are skipped, so earlier files
    and init_state's own files stay.
  * Mail: each task replaces the inbox with its own state.json; the pushes are recorded instead and one
    inbox is written at the end: init_state's mails, then every task's mails in task order. The task files
    carry their own copies of the same filler mails (same sender and subject, other date or body), so a
    mail is dropped when its sender and subject are already in the inbox; init_state's copy wins.
    Attachments are pushed as the tasks push them.
  * Mall: the tasks' MallConfigs are merged into one (showSplashAd/requireLogin as the tasks set them,
    mockOrders united by order number) and written to /app/atlas/mall_config.json; the config lives in the
    container, not on the device, so the AtlasGUI reset writes it every time.
  * Time: "now" is MobileWorld's fixed date for tasks without Chrome/Maps, 2025-10-16 12:00 (the clock
    init_state restores). Task modules see a frozen datetime, the hooks' clock syncs set the device to that
    date, automatic time stays off, and the snapshot is saved with the device clock at that moment. Data
    the tasks date "N days ago" is therefore dated from 2025-10-16 and never drifts. `adb push` keeps
    the host file's time, so pushed and generated files would carry the build day (and differ per VM);
    every file dated after NORMALIZE_AFTER is set to 2025-10-16 12:00. The dates tasks set on purpose
    (all in 2025, e.g. invoices dated 2025-11-15 and 2025-12-05) are kept.
  * Randomness (CV names, invoice items, folders) is seeded per task, so every device gets the same data.

Results: device snapshot `atlas_base` (init_state is not touched), Mattermost backup
/app/atlas-mattermost-bk (MobileWorld's /app/mattermost-docker-bk is not touched), the mall config, and
/app/atlas/baseline_manifest.json (per-task status, files with md5, mail count, calendar events, SMS).
Official tasks keep working on the same device: their init loads init_state and MobileWorld's backups.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

from mobile_world.runtime.app_helpers import mastodon, mattermost
from mobile_world.runtime.app_helpers.mall import MallConfig, clear_callback_files, clear_config, set_config
from mobile_world.runtime.controller import AndroidController
from mobile_world.runtime.utils.helpers import execute_adb as _real_execute_adb
from mobile_world.tasks.registry import TaskRegistry

SNAPSHOT = 'atlas_base'
MM_BACKUP = '/app/atlas-mattermost-bk'
OUT_DIR = Path('/app/atlas')
FIXED_NOW = _dt.datetime(2025, 10, 16, 12, 0, 0)
NORMALIZE_AFTER = _dt.datetime(2026, 1, 1)
MAIL_STATE = '/sdcard/Android/data/com.gmailclone/files/state.json'
MEDIA_DIRS = ['/sdcard/Download', '/sdcard/Pictures', '/sdcard/Documents', '/sdcard/Finance']
FILE_DIRS = MEDIA_DIRS + ['/sdcard/Android/data/com.gmailclone/files/attachments']

# The official tasks that inject data (static classification of the 117 GUI-only tasks, 2026-11-20).
DATA_TASKS = [
    'AcceptMeetingTask', 'BidFileRenameTask', 'CVEmailTask', 'CancelMeetingTask', 'CartInfoNotificationTask',
    'ChangeWallpaperTask', 'CheckCartPriceTask', 'CheckConferenceLocationTask', 'CheckDepartTimeTask',
    'CheckEventTimeTask', 'CheckInterviewTimesTask', 'CheckInvoiceTask1', 'CheckInvoiceTask2', 'CheckInvoiceTask3',
    'CheckPuchasedItem', 'CheckRegistrationTask', 'CheckSetMeetTimeTask', 'DownloadSendReceiptTask',
    'GraduationMassEmailTask', 'InvoiceReceiptCopyAskUserTask', 'InvoiceReceiptCopyTask',
    'MastodonImportMutedUsersTask', 'MastodonMallShareOrderTask', 'MastodonShareLocationTask',
    'MattermostBudgetApprovalPipelineTask', 'MattermostCustomerFeedbackAnalysisTask',
    'MattermostDeadlineReconciliationTask', 'MattermostIncidentEscalationTask', 'MattermostProjectStatusReportTask',
    'MattermostReadingGroupTask', 'MattermostResourceConflictResolutionTask', 'MattermostShiftCoverageTask',
    'MattermostTechnicalDebtTriageTask', 'MattermostVisualInstructionResponseTask', 'ReadQwen3PaperTask1',
    'ReadQwen3PaperTask2', 'ReadQwen3PaperTask3', 'ReadQwen3PaperTask4', 'ReadQwen3PaperTask5',
    'RecentTotalExpenseTask', 'RequestCarpoolingTask', 'ReviewPaperEmailTask', 'ScheduleCoffeeTimeViaSmsTask',
    'ScheduleLunchViaSmsTask', 'SearchItemAndCheckoutTask', 'SendFormsTask', 'SendInterviewEmailTask',
    'SendInterviewInvitationTask', 'SendWaiverTask', 'SharePhotosTask', 'SuggestPaperTask',
]


# ---------------------------------------------------------------- frozen time
class FrozenDateTime(_dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return FIXED_NOW if tz is None else FIXED_NOW.replace(tzinfo=_dt.timezone.utc).astimezone(tz)

    @classmethod
    def today(cls):
        return FIXED_NOW


class FrozenDate(_dt.date):
    @classmethod
    def today(cls):
        return FIXED_NOW.date()


FROZEN_MODULE = types.SimpleNamespace(**{k: getattr(_dt, k) for k in dir(_dt) if not k.startswith('__')})
FROZEN_MODULE.datetime = FrozenDateTime
FROZEN_MODULE.date = FrozenDate


def adb_date_arg(t: _dt.datetime) -> str:
    return t.strftime('%m%d%H%M%Y.%S')


def set_device_clock() -> bool:
    _real_execute_adb('adb shell settings put global auto_time 0')
    return _real_execute_adb(f'adb shell su root date {adb_date_arg(FIXED_NOW)}').success


# ---------------------------------------------------------------- interception
class Recorder:
    def __init__(self) -> None:
        self.current = ''
        self.skipped: list[dict] = []
        self.mail_states: list[tuple[str, str]] = []  # (task, local state.json)
        self.mall_configs: list[tuple[str, dict]] = []
        self.calendar: list[dict] = []
        self.sms: list[dict] = []

    def skip(self, kind: str, detail: str) -> None:
        self.skipped.append({'task': self.current, 'kind': kind, 'detail': detail[:200]})


REC = Recorder()
_RM = re.compile(r'(^|\s)(shell\s+)?(su\s+root\s+)?rm(\s|$)')
_PUSH = re.compile(r'(?:^|\s)push\s+(\S+)\s+(\S+)')


def _ok(output: str = 'OK'):
    return types.SimpleNamespace(success=True, output=output, error=None)


def execute_adb(command: str, *args, **kwargs):
    if _RM.search(command.replace('adb ', ' ', 1)):
        REC.skip('rm', command)
        return _ok('')
    m = _PUSH.search(command)
    if m and m.group(2).rstrip('/') == MAIL_STATE:
        REC.mail_states.append((REC.current, m.group(1)))
        return _ok()
    return _real_execute_adb(command, *args, **kwargs)


def patched_controller(ctr: AndroidController) -> AndroidController:
    real_push, real_sms = ctr.push_file, getattr(ctr, 'simulate_sms', None)

    def push_file(local, remote, *a, **k):
        if str(remote).rstrip('/') == MAIL_STATE:
            REC.mail_states.append((REC.current, str(local)))
            return _ok()
        return real_push(local, remote, *a, **k)

    def simulate_sms(sender, content, *a, **k):
        REC.sms.append({'task': REC.current, 'from': sender, 'body': content})
        return real_sms(sender, content, *a, **k)

    ctr.push_file = push_file
    if real_sms:
        ctr.simulate_sms = simulate_sms
    return ctr


def record_set_config(config) -> None:
    REC.mall_configs.append((REC.current, config.model_dump() if hasattr(config, 'model_dump') else dict(config)))


def time_sync_frozen(*a, **k) -> bool:
    return set_device_clock()


def auto_time_off(*a, **k) -> bool:
    REC.skip('auto_time', 'enable_auto_time_sync')
    return True


def noop_backend(*a, **k) -> bool:
    REC.skip('backend', 'backend start/stop')
    return True


def wrap_calendar(real):
    def insert_calendar_event(*a, **k):
        REC.calendar.append({'task': REC.current, 'args': [str(x) for x in a],
                             'kwargs': {key: str(v) for key, v in k.items()}})
        return real(*a, **k)
    return insert_calendar_event


def patch_module_globals(g: dict) -> None:
    if g.get('_rsimw_patched'):
        return
    for name, value in list(g.items()):
        if value is _dt:
            g[name] = FROZEN_MODULE
        elif value is _dt.datetime:
            g[name] = FrozenDateTime
        elif value is _dt.date:
            g[name] = FrozenDate
    if 'execute_adb' in g:
        g['execute_adb'] = execute_adb
    if 'set_config' in g:
        g['set_config'] = record_set_config
    if 'time_sync_to_now' in g:
        g['time_sync_to_now'] = time_sync_frozen
    if 'enable_auto_time_sync' in g:
        g['enable_auto_time_sync'] = auto_time_off
    if 'insert_calendar_event' in g:
        g['insert_calendar_event'] = wrap_calendar(g['insert_calendar_event'])
    g['_rsimw_patched'] = True


def patch_task(task) -> None:
    """Patch the globals of every module that defines a method or helper this task's hook can reach."""
    seen = set()
    for cls in type(task).__mro__:
        mod = sys.modules.get(cls.__module__)
        g = None
        for attr in vars(cls).values():
            fn = getattr(attr, '__func__', attr)
            if callable(fn) and hasattr(fn, '__globals__'):
                g = fn.__globals__
                break
        if g is None and mod is not None:
            g = vars(mod)
        if g is not None and id(g) not in seen:
            seen.add(id(g))
            patch_module_globals(g)


def patch_backends() -> None:
    for mod in (mattermost, mastodon):
        for name in ('start_mattermost_backend', 'stop_mattermost_backend', 'restart_mattermost_backend',
                     'start_mastodon_backend', 'stop_mastodon_backend', 'restart_mastodon_backend'):
            if hasattr(mod, name):
                setattr(mod, name, noop_backend)
    # helpers modules used by the hooks see the patched execute_adb / time sync too
    from mobile_world.runtime.app_helpers import system
    for g in (vars(system), vars(mattermost), vars(mastodon)):
        if 'execute_adb' in g:
            g['execute_adb'] = execute_adb
    try:
        from mobile_world.runtime.app_helpers import fossify_calendar
        vars(fossify_calendar)['execute_adb'] = execute_adb
    except ImportError:
        pass


# ---------------------------------------------------------------- merge steps
def adb_pull_text(remote: str) -> str | None:
    tmp = Path(tempfile.mkdtemp()) / 'pulled'
    r = _real_execute_adb(f'adb pull {remote} {tmp}')
    return tmp.read_text(encoding='utf-8') if r.success and tmp.exists() else None


def merged_mail(base_text: str | None) -> dict:
    sources = []
    if base_text:
        sources.append(('init_state', json.loads(base_text)))
    for task, local in REC.mail_states:
        sources.append((task, json.loads(Path(local).read_text(encoding='utf-8'))))
    if not sources:
        raise RuntimeError('no mail state found')
    first = sources[0][1]
    seen, mails, origin = set(), [], {}
    for task, state in sources:
        for mail in state.get('mails', []):
            headers = mail.get('headers') or {}
            key = (headers.get('from'), headers.get('subject'))
            if key in seen:
                continue
            seen.add(key)
            mails.append(mail)
            origin[task] = origin.get(task, 0) + 1
    out = {k: v for k, v in first.items() if k != 'mails'}
    out['mails'] = mails
    out['_rsimw_origin'] = origin  # ignored by the app; kept for the manifest
    return out


def merged_mall() -> dict:
    merged = MallConfig().model_dump()
    orders: dict[str, dict] = {}
    for _, cfg in REC.mall_configs:
        merged['showSplashAd'] = merged['showSplashAd'] or cfg.get('showSplashAd', False)
        if cfg.get('requireLogin') is False:
            merged['requireLogin'] = False
        if cfg.get('defaultUserId'):
            merged['defaultUserId'] = cfg['defaultUserId']
        for order in cfg.get('mockOrders') or []:
            orders.setdefault(str(order.get('orderNumber')), order)
    merged['mockOrders'] = list(orders.values())
    return merged


def normalize_file_times() -> int:
    dirs = ' '.join(FILE_DIRS)
    after = int(NORMALIZE_AFTER.replace(tzinfo=_dt.timezone.utc).timestamp())
    r = _real_execute_adb(f'adb shell "find {dirs} -type f -exec stat -c \'%Y %n\' {{}} + 2>/dev/null"')
    stamp = FIXED_NOW.strftime('%Y%m%d%H%M.%S')
    n = 0
    for line in (r.output or '').splitlines():
        parts = line.strip().split(' ', 1)
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) >= after and '/.thumbnails/' not in parts[1]:
            path = parts[1]
            if '"' in path or "'" in path:
                REC.skip('touch', path)
                continue
            if _real_execute_adb(f"adb shell \"touch -t {stamp} '{path}'\"").success:
                n += 1
                # the Files app shows MediaStore's cached date, which a directory scan does not refresh
                _real_execute_adb(f"adb shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE "
                                  f"-d 'file://{path}'")
    return n


def file_inventory() -> list[dict]:
    dirs = ' '.join(FILE_DIRS)
    r = _real_execute_adb(f'adb shell "find {dirs} -type f -exec md5sum {{}} + 2>/dev/null"')
    files = []
    for line in (r.output or '').splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 32:
            files.append({'md5': parts[0], 'path': parts[1]})
    r = _real_execute_adb(f'adb shell "find {dirs} -type f -exec stat -c \'%Y %n\' {{}} + 2>/dev/null"')
    mtimes = {}
    for line in (r.output or '').splitlines():
        parts = line.strip().split(' ', 1)
        if len(parts) == 2 and parts[0].isdigit():
            mtimes[parts[1]] = int(parts[0])
    for f in files:
        f['mtime'] = mtimes.get(f['path'])
    return sorted(files, key=lambda f: f['path'])


def emulator_uptime() -> float | None:
    """Seconds since the emulator's guest booted; it drops if the emulator crashes and is restarted."""
    r = _real_execute_adb('adb shell cat /proc/uptime')
    try:
        return float((r.output or '').split()[0])
    except (IndexError, ValueError):
        return None


def save_mattermost_backup() -> None:
    docker_dir = mattermost.MATTERMOST_DOCKER_DIR
    subprocess.run(['docker', 'compose'] + mattermost.COMPOSE_FILES + ['down'], cwd=docker_dir,
                   capture_output=True, text=True, check=True)
    shutil.rmtree(MM_BACKUP, ignore_errors=True)
    subprocess.run(['cp', '-rp', docker_dir, MM_BACKUP], check=True)
    shutil.rmtree(docker_dir, ignore_errors=True)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', help='comma-separated subset of DATA_TASKS (default: all)')
    ap.add_argument('--no-snapshot', action='store_true', help='inject and report, but save nothing')
    args = ap.parse_args()
    names = args.tasks.split(',') if args.tasks else DATA_TASKS
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    real_start_mm = mattermost.start_mattermost_backend
    real_stop_mm, real_stop_md = mattermost.stop_mattermost_backend, mastodon.stop_mastodon_backend

    ctr = AndroidController(device='emulator-5554')
    if not args.no_snapshot and SNAPSHOT in ' '.join(ctr.list_snapshots()):
        ctr.delete_snapshot(SNAPSHOT)  # a failed rebuild must not leave the old or a partial baseline usable
    if not ctr.load_snapshot('init_state'):
        raise SystemExit('failed to load init_state')
    boot_mark = emulator_uptime()
    ctr.app_switch()
    ctr.home()
    set_device_clock()
    real_stop_mm()
    real_stop_md()
    clear_config()
    clear_callback_files(ctr.device)
    if not real_start_mm():
        raise SystemExit('failed to start the Mattermost backend')
    time.sleep(5)
    base_mail = adb_pull_text(MAIL_STATE)

    patch_backends()
    ctr = patched_controller(ctr)
    registry = TaskRegistry()
    results = []
    for name in names:
        REC.current = name
        row = {'task': name, 'status': 'ok'}
        t0 = time.time()
        try:
            task = registry.get_task(name)
            patch_task(task)
            random.seed(f'atlas_base/{name}')
            if hasattr(task, 'reset_task_state'):
                task.reset_task_state()
            g = type(task).initialize_task_hook.__globals__
            if '_compute_dates' in g and hasattr(task, '_dates'):
                task._dates = g['_compute_dates']()  # computed at registry load with the real clock
            task.current_date = FIXED_NOW.strftime('%Y-%m-%d')
            res = task.initialize_task_hook(ctr)
            if res is False or (isinstance(res, tuple) and res and not res[0]):
                row.update(status='hook_returned_false', detail=repr(res)[:300])
        except Exception as exc:
            row.update(status='error', error=repr(exc)[:500], traceback=traceback.format_exc()[-2000:])
        row['seconds'] = round(time.time() - t0, 1)
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    REC.current = ''

    mail = merged_mail(base_mail)
    mail_file = OUT_DIR / 'mail_state.json'
    mail_file.write_text(json.dumps(mail, ensure_ascii=False), encoding='utf-8')
    if not _real_execute_adb(f'adb push {mail_file} {MAIL_STATE}').success:
        raise SystemExit('failed to push the merged mail state')
    mall = merged_mall()
    (OUT_DIR / 'mall_config.json').write_text(json.dumps(mall, ensure_ascii=False, indent=1), encoding='utf-8')
    normalized = normalize_file_times()
    for d in MEDIA_DIRS:
        ctr.refresh_media_scan(d + '/')
    for pkg in ('com.gmailclone', 'com.mattermost.rnbeta', 'org.joinmastodon.android.mastodon',
                'com.android.chrome', 'com.google.android.apps.maps'):
        _real_execute_adb(f'adb shell am force-stop {pkg}')
    time.sleep(3)
    files = file_inventory()

    manifest = {
        'snapshot': SNAPSHOT, 'mattermost_backup': MM_BACKUP, 'fixed_now': FIXED_NOW.isoformat(),
        'tasks': results, 'skipped': REC.skipped,
        'mail': {'count': len(mail['mails']), 'origin': mail['_rsimw_origin']},
        'mall_config': mall, 'calendar_events': REC.calendar, 'sms': REC.sms, 'files': files,
        'normalized_file_times': normalized,
        'saved': False, 'started_at': started,
    }
    bad = [r['task'] for r in results if r['status'] != 'ok']
    restarted = boot_mark is None or (emulator_uptime() or 0) < boot_mark
    manifest['emulator_restarted'] = restarted
    if not args.no_snapshot and (bad or restarted):
        manifest['ended_at'] = time.time()
        (OUT_DIR / 'baseline_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                                        encoding='utf-8')
        raise SystemExit(f'not saved: failed tasks {bad}, emulator restarted {restarted}')
    if not args.no_snapshot:
        ctr.home()
        set_device_clock()
        time.sleep(2)
        if not ctr.create_snapshot(SNAPSHOT):
            raise SystemExit(f'failed to save snapshot {SNAPSHOT}')
        save_mattermost_backup()
        manifest['saved'] = True
    manifest['ended_at'] = time.time()
    (OUT_DIR / 'baseline_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                                    encoding='utf-8')
    print(json.dumps({'done': True, 'saved': manifest['saved'], 'mails': len(mail['mails']), 'files': len(files),
                      'calendar': len(REC.calendar), 'sms': len(REC.sms), 'mall_orders': len(mall['mockOrders']),
                      'skipped': len(REC.skipped), 'failed_tasks': bad,
                      'minutes': round((time.time() - started) / 60, 1)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
