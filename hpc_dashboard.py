#!/usr/bin/env python3
"""HPC Dashboard: fullscreen Slurm and Run:AI workload dashboard."""
import argparse
import getpass
import json
import math
import os
import re
import select
import shutil
import queue as queues
import subprocess
import threading
import termios
import tty
import sys
import time
from collections import defaultdict
from dataclasses import replace

from hpc_dashboard_model import Job, clean

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

GREY = '#707070'


def number(value, default=0):
    if isinstance(value, dict):
        if value.get('infinite'):
            return math.inf
        return value.get('number', default) if value.get('set', True) else default
    return default if value is None else value


def duration(seconds):
    if seconds == math.inf:
        return 'unlimited'
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f'{days}-{hours:02}:{minutes:02}:{seconds:02}'
    if hours:
        return f'{hours}:{minutes:02}:{seconds:02}'
    return f'{minutes}:{seconds:02}'


def parse_duration(value):
    if value.upper() in ('UNLIMITED', 'INFINITE'):
        return math.inf
    if value.upper() in ('N/A', 'NOT_SET', 'INVALID', ''):
        return None
    days = 0
    if '-' in value:
        day, value = value.split('-', 1)
        days = int(day)
    parts = [int(p) for p in value.split(':')]
    if len(parts) == 1:
        return days * 86400 + parts[0] * 60
    if len(parts) == 2:
        return days * 86400 + parts[0] * 60 + parts[1]
    return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def memory_mib(value):
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([KMGTPE]?)(?:[cn])?', str(value), re.I)
    if not match:
        return None
    amount, unit = match.groups()
    return float(amount) * {'': 1, 'K': 1 / 1024, 'M': 1, 'G': 1024,
                           'T': 1024**2, 'P': 1024**3, 'E': 1024**4}[unit.upper()]


def memory_label(mib):
    if mib is None:
        return 'RAM unknown'
    if mib == 0:
        return 'all node RAM'
    for divisor, unit in [(1024**2, 'TiB'), (1024, 'GiB'), (1, 'MiB')]:
        if mib >= divisor:
            return f'{mib / divisor:g} {unit} RAM'
    return f'{mib:g} MiB RAM'


def tres(value):
    return dict(item.split('=', 1) for item in (value or '').split(',') if '=' in item)


def gpu_label(resources, requested=''):
    typed = []
    total = resources.get('gres/gpu')
    for key, count in resources.items():
        if key.startswith('gres/gpu:'):
            typed.append(f'{count} × {key.split(":", 1)[1]}')
    if typed:
        return ', '.join(typed)
    if total and total != '0':
        return f'{total} × GPU (type unspecified)'
    # Older releases may expose GRES only as gpu:type:count.
    found = re.findall(r'(?:^|,)(?:gres/)?gpu(?::([^,:()]+))?:(\d+)', requested)
    if found:
        return ', '.join(f'{count} × {kind or "GPU (type unspecified)"}' for kind, count in found)
    if requested in ('N/A', 'Unknown', 'UNKNOWN') or 'gpu' in requested.lower():
        return 'GPU unknown'
    return 'no GPU'


def from_json(raw, now):
    states = raw.get('job_state', [])
    state = ', '.join(states) if isinstance(states, list) else str(states)
    pending = 'PENDING' in state
    resources = tres(raw.get('tres_alloc_str') if not pending else '')
    resources = resources or tres(raw.get('tres_req_str'))
    cpus = int(resources.get('cpu', number(raw.get('cpus'))))
    nodes = int(resources.get('node', number(raw.get('node_count'), 1)))
    memory = memory_mib(resources['mem']) if 'mem' in resources else None
    if memory is None:
        per_cpu = number(raw.get('memory_per_cpu'))
        per_node = number(raw.get('memory_per_node'))
        if per_cpu or (isinstance(raw.get('memory_per_cpu'), dict) and raw['memory_per_cpu'].get('set')):
            memory = per_cpu * cpus
        elif per_node or (isinstance(raw.get('memory_per_node'), dict) and raw['memory_per_node'].get('set')):
            memory = per_node * nodes
    start = number(raw.get('start_time'))
    end = number(raw.get('end_time'))
    suspend = number(raw.get('suspend_time'))
    before_suspend = number(raw.get('pre_sus_time'))
    elapsed = 0
    if not pending and start and start <= now:
        if 'SUSPENDED' in state:
            elapsed = before_suspend
        elif suspend:
            elapsed = before_suspend + max(0, (min(now, end) if end else now) - suspend)
        else:
            elapsed = max(0, (min(now, end) if end else now) - start)
    limit = number(raw.get('time_limit'), None)
    if limit is not None:
        limit *= 60
    job_id = str(raw.get('job_id', '?'))
    array_id = number(raw.get('array_job_id'))
    task_id = number(raw.get('array_task_id'), None)
    task_string = raw.get('array_task_string')
    if array_id and task_string:
        job_id = f'{array_id}_[{task_string}]'
    elif array_id and task_id is not None and task_id != 4294967294:
        job_id = f'{array_id}_{task_id}'
    if number(raw.get('het_job_id')):
        job_id = f'{number(raw["het_job_id"])}+{number(raw.get("het_job_offset"))}'
    reason = raw.get('state_description') or raw.get('state_reason') or ''
    return Job(job_id, clean(raw.get('name')), clean(raw.get('user_name')), state,
               clean(raw.get('partition')), clean(raw.get('nodes')), cpus, memory,
               gpu_label(resources, raw.get('tres_per_node', '')), elapsed, limit,
               clean(raw.get('comment')), clean(reason))


# ASCII unit separator avoids collisions with ordinary names and comments.
SEPARATOR = '\x1f'
FIELDS = ['%i', '%j', '%u', '%T', '%P', '%N', '%C', '%m', '%D', '%M', '%l', '%b', '%k', '%r']


def from_text(line):
    values = line.split(SEPARATOR)
    if len(values) != len(FIELDS):
        raise ValueError('Cannot parse legacy squeue output; use a Slurm version with --json')
    jid, name, user, state, partition, nodes, cpu, mem, nnode, elapsed, limit, gres, comment, reason = values
    ram = memory_mib(mem)
    if ram is not None:
        ram *= int(cpu) if mem.endswith('c') else int(nnode)
    gpu = gpu_label({}, gres)
    # Legacy %b is a per-node request, not an allocated job-wide GPU total.
    if int(nnode) > 1 and ' × ' in gpu:
        gpu += ' per node'
    return Job(jid, clean(name), clean(user), state, partition, nodes, int(cpu), ram,
               gpu, parse_duration(elapsed) or 0, parse_duration(limit),
               '' if comment in ('(null)', 'N/A') else clean(comment), clean(reason))


class Queue:
    """Slurm backend. Retains legacy JSON/text fallback and telemetry semantics."""
    supports_steps = True

    def __init__(self, timeout=10):
        self.timeout = timeout
        self.legacy = False
        self.steps_json = True

    def run(self, args):
        try:
            return subprocess.run(['squeue', *args], capture_output=True, text=True,
                                  timeout=self.timeout, check=False)
        except FileNotFoundError as exc:
            raise RuntimeError('squeue is not installed or not on PATH') from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f'Slurm did not respond within {self.timeout:g} seconds') from exc

    def fetch(self, me=None):
        filters = ['--user', me] if me else []
        if not self.legacy:
            result = self.run(['--json', *filters])
            if result.returncode:
                error = result.stderr.lower()
                if 'json' in error and any(s in error for s in ('unrecognized', 'unknown', 'invalid option', 'not supported')):
                    self.legacy = True
                else:
                    raise RuntimeError(clean(result.stderr.strip()) or 'squeue failed')
            else:
                data = json.loads(result.stdout)
                if data.get('errors'):
                    raise RuntimeError('Slurm returned errors: ' + clean(str(data['errors'])))
                return [from_json(job, time.time()) for job in data.get('jobs', [])]
        result = self.run(['--noheader', '--noconvert', '--format', SEPARATOR.join(FIELDS), *filters])
        if result.returncode:
            raise RuntimeError(clean(result.stderr.strip()) or 'squeue failed')
        return [from_text(line) for line in result.stdout.splitlines() if line.strip()]

    def fetch_steps(self, me=None):
        """Count RUNNING steps in one query; unavailable states are not zero."""
        if self.legacy or not self.steps_json:
            return None
        filters = ['--user', me] if me else []
        try:
            result = self.run(['--steps', '--json', *filters])
        except RuntimeError:
            return None
        if result.returncode:
            error = result.stderr.lower()
            if 'json' in error and any(s in error for s in ('unrecognized', 'unknown', 'invalid option', 'not supported')):
                self.steps_json = False
            return None
        try:
            data = json.loads(result.stdout)
            if not isinstance(data, dict) or data.get('errors') or not isinstance(data.get('steps'), list):
                return None
            steps = defaultdict(set)
            for raw in data['steps']:
                step = raw.get('id', '')
                states = raw.get('state')
                states = [states] if isinstance(states, str) else states
                if (not isinstance(step, str) or
                        not re.fullmatch(r'\d+(?:_\d+)?(?:\+\d+)?\.[\w-]+', step) or
                        not isinstance(states, list) or not states or
                        not all(isinstance(state, str) for state in states)):
                    return None
                if 'RUNNING' not in states:
                    continue
                job_id = step.rsplit('.', 1)[0]
                array = raw.get('array') or {}
                array_id = number(array.get('job_id'))
                task_id = number(array.get('task_id'), None)
                if array_id and task_id is not None and task_id != 4294967294:
                    job_id = f'{array_id}_{task_id}'
                steps[job_id].add(step)
            return {job_id: len(ids) for job_id, ids in steps.items()}
        except (ValueError, TypeError, AttributeError):
            return None


def job_lines(job, indent='', compact=False, usage=None, width=None):
    state_color = 'green' if job.state == 'RUNNING' else 'yellow' if job.state == 'PENDING' else 'cyan'
    # Reserve a right-hand status column; preserve complete names on the left.
    title = Text(indent + (job.id if job.backend == 'runai' else job.id + ' · ' + job.name), style='bold', overflow='fold')
    status = Text('')
    status.append(job.state, style=state_color)
    if job.pod_summary:
        status.append(' · ' + job.pod_summary, style=GREY)
    if job.steps_queried:
        if job.step_count is None:
            status.append(' · running steps ?', style=GREY)
        else:
            status.append(f' · {job.step_count} running step' + ('' if job.step_count == 1 else 's'), style=GREY)
    if width is None or status.cell_len > width:
        yield title + Text('  ') + status
    else:
        available = width - status.cell_len - 2
        if available > len(indent) + 2:
            titles = wrap_lines([title], available)
            titles[0].pad_right(width - status.cell_len - titles[0].cell_len)
            yield titles[0] + status
            yield from titles[1:]
        else:
            # Narrow terminals: put the right-aligned status on its own line.
            yield title
            yield Text(' ' * (width - status.cell_len), style='bold') + status
    def detail(label, value):
        text = Text(indent + '  ' + f'{label:<11}', style=GREY, overflow='fold')
        text.append(value, style='default')
        return text
    if job.tag.strip():
        yield detail('Tag', job.tag)
    if job.comment.strip():
        yield detail('Purpose' if job.backend == 'runai' else 'Comment', job.comment)
    yield detail('Location', job.partition + ' · ' + (job.nodes or 'not allocated'))
    resources = job.resource_details or f'{job.gpu} · {memory_label(job.memory)} · {job.cpus} CPUs'
    timing = (duration(job.elapsed) if job.elapsed is not None else 'unknown') + '/' + (duration(job.limit) if job.limit is not None else 'unknown')
    if compact:
        yield detail('Resources', resources + ' · Time ' + timing)
    else:
        yield detail('Resources', resources)
        yield detail('Time', timing)
    if usage is not None:
        value = clean(usage)
        if job.gpu == 'no GPU':
            value = value.removesuffix(' · no GPU')
        else:
            cpu_ram, separator, gpu_vram = value.partition(' · GPU ')
            if separator:
                value = cpu_ram + '\nGPU ' + gpu_vram
        yield detail('Usage', value)
    if job.reason not in ('', 'None', '(null)') and (job.state == 'PENDING' or job.backend == 'runai'):
        yield detail('Waiting' if job.state == 'PENDING' else 'Reason', job.reason)


def wrap_lines(lines, width):
    """Wrap without ellipses, aligning detail continuations under their values."""
    console = Console(width=width)
    result = []
    for line in lines:
        plain = line.plain
        indent = len(plain) - len(plain.lstrip(' '))
        detail = plain.lstrip().startswith(('Comment ', 'Purpose ', 'Tag ', 'Location ', 'Resources ', 'Time ', 'Waiting ', 'Reason ', 'Usage '))
        prefix = indent + 11 if detail else indent + 2
        if not plain or line.cell_len <= width and '\n' not in plain:
            result.append(line)
            continue
        if detail:
            head = line[:prefix]
            chunks = line[prefix:].wrap(console, max(1, width - prefix), overflow='fold')
            for index, chunk in enumerate(chunks):
                result.append((head if index == 0 else Text(' ' * prefix)) + chunk)
        else:
            chunks = line.wrap(console, max(1, width - prefix), overflow='fold')
            for index, chunk in enumerate(chunks):
                result.append((Text('') if index == 0 else Text(' ' * prefix)) + chunk)
    return result


def render(jobs, user, compact=False, width=80, usage=None):
    by_project = bool(jobs) and all(job.backend == 'runai' for job in jobs)
    own = [job for job in jobs if job.user == user]
    others = defaultdict(list)
    for job in jobs:
        if job.user != user:
            others[job.user].append(job)
    def sort(jobs):
        return sorted(jobs, key=lambda j: (0 if j.state == 'RUNNING' else 1 if j.state == 'PENDING' else 2, j.id))
    def append_jobs(lines, jobs, indent='', own_jobs=False):
        groups = defaultdict(list)
        for job in jobs:
            groups[job.partition or job.namespace or 'Unknown project' if by_project else ''].append(job)
        for project, group in sorted(groups.items()):
            if by_project:
                lines.append(Text(''))
                lines.append(Text(f'{indent}PROJECT · {project} · {len(group)} jobs',
                                  style='bold #ffffff on #000000'))
            for job in sort(group):
                lines.append(Text(''))
                lines.extend(job_lines(job, indent=indent + ('  ' if by_project else ''),
                                       compact=compact, width=width,
                                       usage=(usage or {}).get(job.id) if own_jobs else None))
    lines = [Text(f'MY JOBS · {user} · {len(own)} jobs', style='bold #ffffff on #000000')]
    append_jobs(lines, own, own_jobs=True)
    if not own:
        lines.extend([Text(''), Text('  No active jobs.', style=GREY)])
    if others:
        lines.extend([Text(''), Text(f'OTHER USERS · {sum(map(len, others.values()))} jobs', style='bold #ffffff on #000000')])
        for name, group in sorted(others.items()):
            lines.append(Text(''))
            lines.append(Text(name, style='bold #ffffff on #000000'))
            append_jobs(lines, group, indent='  ')
    return Group(*wrap_lines(lines, width))


class QueueCache:
    """Render at 1 Hz without polling the scheduler at 1 Hz."""
    def __init__(self, queue, user=None, interval=5):
        self.queue = queue
        self.user = user
        self.interval = interval
        self.jobs = None
        self.fetched = 0
        self.attempted = -math.inf
        self.error = None

    def fetch(self):
        now = time.monotonic()
        if now - self.attempted >= self.interval:
            # Back off from completion, including slow failures and initial errors.
            try:
                jobs = self.queue.fetch(self.user)
                if getattr(self.queue, 'supports_steps', True):
                    counts = self.queue.fetch_steps(self.user)
                    jobs = [replace(job, step_count=counts.get(job.id, 0) if counts is not None else None,
                                    steps_queried=True) for job in jobs]
                self.jobs = jobs
                warnings = getattr(self.queue, 'warnings', [])
                self.error = '; '.join(warnings) if isinstance(warnings, list) and warnings else None
                self.fetched = time.monotonic()
            except Exception as exc:
                self.error = clean(exc)
                raise
            finally:
                now = self.attempted = time.monotonic()
        if self.jobs is None:
            raise RuntimeError(self.error or 'Queue unavailable')
        age = max(0, now - self.fetched)
        return [replace(job, elapsed=job.elapsed + age)
                if job.state == 'RUNNING' and job.elapsed is not None and (job.backend == 'slurm' or not self.error) else job for job in self.jobs]


class RefreshWorker:
    """One daemon worker and one result slot; a stalled fetch cannot stall input.

    Only the worker accesses queue/telemetry state. Shutdown never joins blocked
    scheduler/NFS work, and requests cannot accumulate or spawn replacement workers.
    """
    def __init__(self, fetch):
        self.fetch = fetch
        self.pending = False
        self.started = 0
        self.results = queues.Queue(maxsize=1)
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._run, name='hpcd-refresh', daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.closed.set()
        self.wake.set()

    def request(self):
        if self.pending or self.closed.is_set():
            return False
        self.pending = True
        self.started = time.monotonic()
        self.wake.set()
        return True

    def take(self):
        try:
            result = self.results.get_nowait()
        except queues.Empty:
            return None
        self.pending = False
        return result

    def _run(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            if self.closed.is_set():
                return
            try:
                result = (self.fetch(), None)
            except Exception as exc:
                result = (None, exc)
            if self.closed.is_set():
                return
            self.results.put_nowait(result)


class Viewport:
    """Keep a bounded scroll offset across refreshes and terminal resizes."""
    def __init__(self):
        self.offset = 0

    def render(self, content, width, height, action=None):
        lines = list(content.renderables)
        height = max(1, height)
        size = max(0, height - 1)
        maximum = max(0, len(lines) - max(1, size))
        half = max(1, size // 2)
        moves = {'up': -1, 'down': 1, 'page-up': -size,
                 'page-down': size, 'half-up': -half, 'half-down': half,
                 'wheel-up': -3, 'wheel-down': 3}
        if action == 'home':
            self.offset = 0
        elif action == 'end':
            self.offset = maximum
        else:
            self.offset += moves.get(action, 0)
        self.offset = min(maximum, max(0, self.offset))
        start = self.offset + 1 if lines and size else 0
        end = min(len(lines), self.offset + size) if size else 0
        footer = Text(f'{start}-{end}/{len(lines)} · j/k ↑↓ · u/d half · PgUp/PgDn Home/End · q quit', style=GREY)
        footer.truncate(max(1, width), overflow='ellipsis')
        visible = lines[self.offset:self.offset + size]
        return Group(*visible, *(Text('') for _ in range(size - len(visible))), footer)


class WatchKeys:
    """Temporary cbreak input; preserve Ctrl-C and always restore the terminal."""
    def __init__(self, mouse=False):
        self.mouse = mouse
        self.action = None
    def __enter__(self):
        self.fd = None
        self.saved = None
        try:
            fd = sys.stdin.fileno()
            if os.isatty(fd):
                self.saved = termios.tcgetattr(fd)
                self.fd = fd
                tty.setcbreak(fd)
                attrs = termios.tcgetattr(fd)
                # Cbreak retains IXON: an accidental Ctrl-S otherwise stops Rich
                # output (and can block exit cleanup) until Ctrl-Q is pressed.
                attrs[0] &= ~(termios.IXON | termios.IXOFF)
                termios.tcsetattr(fd, termios.TCSANOW, attrs)
                if self.mouse:
                    sys.stdout.write('\x1b[?1000h\x1b[?1006h')
                    sys.stdout.flush()
        except (OSError, ValueError, AttributeError, termios.error):
            self.__exit__(None, None, None)
        return self

    def __exit__(self, *exc):
        try:
            if self.mouse and self.fd is not None:
                sys.stdout.write('\x1b[?1006l\x1b[?1000l')
                sys.stdout.flush()
        finally:
            if self.fd is not None and self.saved is not None:
                try:
                    termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
                except (OSError, termios.error):
                    pass
            self.fd = None

    def wait(self, interval):
        self.action = None
        if self.fd is None:
            time.sleep(interval)
            return False
        deadline = time.monotonic() + interval
        while True:
            remaining = max(0, deadline - time.monotonic())
            if not select.select([self.fd], [], [], remaining)[0]:
                return False
            data = os.read(self.fd, 1024)
            if not data:
                return True  # Input terminal closed.
            if b'\x1b' in data and select.select([self.fd], [], [], 0.03)[0]:
                data += os.read(self.fd, 1024)
            sequences = re.findall(rb'\x1b(?:\[[0-?]*[ -/]*[@-~]|O.)', data)
            plain = re.sub(rb'\x1b(?:\[[0-?]*[ -/]*[@-~]|O.)', b'', data)
            if b'q' in plain or b'\x1b' in plain:
                return True
            actions = {b'\x1b[A': 'up', b'\x1b[B': 'down',
                       b'\x1bOA': 'up', b'\x1bOB': 'down',
                       b'\x1b[5~': 'page-up', b'\x1b[6~': 'page-down',
                       b'\x1b[H': 'home', b'\x1b[F': 'end',
                       b'\x1bOH': 'home', b'\x1bOF': 'end',
                       b'\x1b[1~': 'home', b'\x1b[4~': 'end',
                       b'\x1b[7~': 'home', b'\x1b[8~': 'end'}
            for sequence in sequences:
                action = actions.get(sequence)
                wheel = re.fullmatch(rb'\x1b\[<(\d+);\d+;\d+M', sequence)
                if wheel:
                    button = int(wheel[1])
                    if button & 64:
                        action = 'wheel-down' if button & 1 else 'wheel-up'
                if action:
                    self.action = action
            letters = {ord('j'): 'down', ord('k'): 'up',
                       ord('u'): 'half-up', ord('d'): 'half-down'}
            for letter in plain:
                if letter in letters:
                    self.action = letters[letter]
            if self.action:
                return False
            if time.monotonic() >= deadline:
                return False


def positive(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError('must be a finite positive number')
    return result


def choose_backend(requested):
    if requested != 'auto':
        return requested
    slurm = bool(shutil.which('squeue'))
    runai = bool(shutil.which('kubectl'))
    if slurm and runai:
        raise RuntimeError('Both scheduler clients found; select --backend slurm or --backend runai')
    if slurm:
        return 'slurm'
    if runai:
        return 'runai'
    raise RuntimeError('No scheduler client found; install squeue or kubectl')


def main():
    parser = argparse.ArgumentParser(description='HPC Dashboard: fullscreen Slurm/Run:AI dashboard. Active jobs only by default. Slurm usage collectors persist in your jobs; Run:AI is read-only. Time is elapsed/limit.')
    parser.add_argument('--backend', choices=('auto', 'slurm', 'runai'), default='auto', help='scheduler backend (auto detects installed clients; ambiguous hosts require explicit selection)')
    parser.add_argument('-p', '--project', action='append', default=[], help='Run:AI project; repeat for multiple projects (default: accessible Run:AI projects)')
    parser.add_argument('--namespace', action='append', default=[], help='explicit Kubernetes namespace; repeat to select multiple namespaces')
    parser.add_argument('--context', help='Kubernetes context; requires --project or --namespace')
    parser.add_argument('--user', help='override own-job identity (Run:AI normally uses kubectl auth whoami)')
    parser.add_argument('--state', action='append', default=[], help='show only this state; repeat or use comma-separated states, e.g. running,pending')
    parser.add_argument('--include-finished', action='store_true', help='also show retained terminal Run:AI workloads; --state takes precedence')
    parser.add_argument('--me', action='store_true', help='show only your jobs')
    parser.add_argument('--watch', action=argparse.BooleanOptionalAction, default=None, help='fullscreen refresh (default on terminals); q, Escape, or Ctrl-C to stop; --no-watch for a snapshot')
    parser.add_argument('--interval', type=positive, default=1, help='display refresh in seconds (default: 1; queue queried every 5s)')
    parser.add_argument('--usage', action=argparse.BooleanOptionalAction, default=True, help='Slurm: start/reuse persistent collectors (default: enabled); Run:AI: show utilization unavailable, never launch collectors')
    parser.add_argument('--timeout', type=positive, default=10, help='scheduler query timeout (default: 10)')
    parser.add_argument('--compact', action='store_true', help='combine resources and time')
    parser.add_argument('--no-color', action='store_true', help='disable colors')
    args = parser.parse_args()
    console = Console(no_color=args.no_color or 'NO_COLOR' in os.environ, highlight=False)
    user = getpass.getuser()
    if args.watch is None:
        args.watch = console.is_terminal
    if args.watch and not console.is_terminal:
        parser.error('--watch requires a terminal; use --no-watch for piped output')
    try:
        backend = choose_backend(args.backend)
    except RuntimeError as exc:
        parser.error(str(exc))
    if backend == 'slurm' and (args.project or args.namespace or args.context or args.include_finished):
        parser.error('--project, --namespace, --context and --include-finished require --backend runai')
    states = [state.strip().upper() for value in args.state for state in value.split(',') if state.strip()]
    user = args.user or user
    scheduler = Queue(args.timeout)
    if backend == 'runai':
        from hpc_dashboard_runai import RunaiQueue
        scheduler = RunaiQueue(args.timeout, projects=args.project, namespaces=args.namespace,
                               context=args.context, include_finished=args.include_finished,
                               states=states, user=args.user)
    queue = QueueCache(scheduler, user if args.me else None)
    telemetry = None
    if args.usage and backend == 'slurm':
        # Resolve sibling module even when invoked through ~/.local/bin/hpcd.
        sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
        from hpc_dashboard_telemetry import Telemetry
        telemetry = Telemetry(user, timeout=args.timeout)
    def frame():
        jobs = queue.fetch()
        if backend == 'slurm' and states:
            jobs = [job for job in jobs if job.state in states]
        usage = None
        if backend == 'runai' and args.usage:
            usage = {job.id: 'Unavailable: Run:AI metrics not configured (no collectors started)'
                     for job in jobs if job.user == scheduler.user and job.state == 'RUNNING'}
        if telemetry is not None:
            try:
                usage = telemetry.fetch(jobs)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                usage = {job.id: 'Telemetry unavailable: ' + clean(exc)
                         for job in jobs if job.user == user and job.state == 'RUNNING'}
        return jobs, usage, queue.error
    def display(snapshot):
        jobs, usage, _ = snapshot
        identity = scheduler.user if backend == 'runai' else user
        content = render(jobs, identity or user, args.compact, console.width, usage=usage)
        if backend == 'runai':
            scopes = ', '.join(project for project, _ in scheduler.scopes or [])
            heading = Text('RUN:AI · ' + clean(scheduler.context) + ' · ' + clean(scopes), style=GREY)
            content = Group(*wrap_lines([heading], console.width), *content.renderables)
        return content
    try:
        if not args.watch:
            snapshot = frame()
            console.print(display(snapshot))
            if snapshot[2]:
                Console(stderr=True, no_color=args.no_color).print(Text('hpc-dashboard: ' + clean(snapshot[2]), style='yellow'))
            return 0
        # Enter the terminal before the first fetch; even startup is cancellable.
        initial = Group(Text('Loading queue…', style=GREY))
        viewport = Viewport()
        with WatchKeys(mouse=True) as keys, Live(viewport.render(initial, console.width, console.height), console=console, screen=True, auto_refresh=False, vertical_overflow='crop') as live, RefreshWorker(frame) as worker:
            next_refresh = time.monotonic()
            last_good = None
            last_paint = -math.inf
            dimensions = (console.width, console.height)
            snapshot = None
            error = None
            while True:
                now = time.monotonic()
                result = worker.take()
                if result is not None:
                    content, exc = result
                    if exc is None:
                        snapshot, error, last_good = content, content[2], now
                    else:
                        error = clean(exc) or type(exc).__name__
                    next_refresh = now + args.interval
                if now >= next_refresh:
                    worker.request()
                size = (console.width, console.height)
                if result is not None or keys.action or size != dimensions or now - last_paint >= 1:
                    # Reflow cached data on the UI thread at the current width,
                    # including resize/scroll actions while acquisition is stalled.
                    if snapshot is not None:
                        initial = display(snapshot)
                    view = viewport.render(initial, *size, keys.action)
                    status = []
                    if worker.pending and now - worker.started >= 1:
                        status.append(f'Refreshing {now - worker.started:.0f}s')
                    if status or error:
                        if last_good is not None:
                            status.append(f'last display {now - last_good:.0f}s ago')
                        label = 'Refresh failed' if error else status.pop(0)
                        if error and 'run `runai login`' in error:
                            label = 'Reauthenticate: runai login'
                        if error:
                            status.append(' '.join(error.splitlines()))
                        line_range = view.renderables[-1].plain.split(' · ', 1)[0]
                        footer = Text(label + ' · q quit · ' + line_range + ' · ' + ' · '.join(status), style='red' if error else GREY)
                        footer.truncate(max(1, size[0]), overflow='ellipsis')
                        view = Group(*view.renderables[:-1], footer)
                    live.update(view, refresh=True)
                    last_paint, dimensions = now, size
                # Poll completed work without busy-spinning or adding key latency.
                delay = 0.1 if worker.pending else min(0.1, max(0, next_refresh - time.monotonic()))
                if keys.wait(delay):
                    return 0
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        return 0
    except (RuntimeError, ValueError, TypeError, KeyError) as exc:
        Console(stderr=True, no_color=args.no_color).print(Text('hpc-dashboard: ' + clean(exc), style='red'))
        return 1


if __name__ == '__main__':
    sys.exit(main())
