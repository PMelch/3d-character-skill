#!/usr/bin/env python3
"""Install the portable skill, with an interactive destination chooser."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from datetime import datetime

NAME = 'game-character-workflow'
SOURCE = Path(__file__).resolve().parents[1] / 'skills' / NAME
LAYOUTS = {'agent': '.agent/skills', 'claude': '.claude/skills', 'ai-skills': '.config/ai-skills'}
DISCOVERY = {'codex': '.agents/skills', 'claude': '.claude/skills', 'gemini': '.agents/skills',
             'cursor': '.agents/skills', 'grok': '.agents/skills', 'grok-cli': '.grok/skills'}
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', '.skill-install.json')


def inventory(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file()
            and '__pycache__' not in p.parts and p.suffix != '.pyc'
            and p.name not in ('.DS_Store', '.skill-install.json')}


def place(source, target, mode='copy', update=False):
    source, target = source.resolve(), target.absolute()
    if target.resolve() == source:
        return 'already-linked'
    if source in target.resolve().parents:
        raise ValueError('Destination must be outside the source skill')
    exists = target.exists() or target.is_symlink()
    if exists:
        if target.is_dir() and inventory(target) == inventory(source):
            return 'unchanged'
        if not update:
            raise FileExistsError(f'Existing different skill: {target}. Review it or use --update (creates a backup).')
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        target.rename(target.with_name(target.name + '.backup-' + stamp))
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'symlink':
        try:
            target.symlink_to(os.path.relpath(source, target.parent), target_is_directory=True)
            return 'linked'
        except OSError:
            # Native Windows often needs Developer Mode/admin privileges for symlinks.
            pass
    with tempfile.TemporaryDirectory(prefix='.skill-install-', dir=target.parent) as temp:
        staged = Path(temp) / NAME
        shutil.copytree(source, staged, ignore=IGNORE)
        staged.rename(target)
    return 'copied'


def prompt_destination():
    if not sys.stdin.isatty():
        raise ValueError('Interactive installation needs a terminal. Specify --layout or --target for an agent/CI.')
    choices = list(LAYOUTS)
    print('Where should the skill be installed?')
    for i, key in enumerate(choices, 1):
        print(f'  {i}. {LAYOUTS[key]}')
    while True:
        selected = input('Destination [1-3]: ').strip()
        if selected in ('1', '2', '3'):
            return choices[int(selected)-1]
        print('Please enter 1, 2, or 3.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    destination = p.add_mutually_exclusive_group()
    destination.add_argument('--layout', choices=LAYOUTS)
    destination.add_argument('--target', type=Path, help='Skills parent directory; the skill name is appended')
    p.add_argument('--scope', choices=('user','project'), default='user')
    p.add_argument('--project', type=Path, default=Path.cwd())
    p.add_argument('--mode', choices=('copy','symlink'), default='copy')
    p.add_argument('--register', nargs='+', choices=(*DISCOVERY, 'all', 'none'), default=['all'],
                   help='Native discovery aliases; all = Codex, Claude, Gemini, Cursor/Grok Build')
    p.add_argument('--update', action='store_true', help='Back up differing destinations before replacing them')
    args = p.parse_args(argv)
    base = Path.home() if args.scope == 'user' else args.project.expanduser().resolve()
    try:
        if args.target:
            parent = args.target.expanduser().absolute()
        else:
            layout = args.layout or prompt_destination()
            parent = base / LAYOUTS[layout]
        target = parent / NAME
        agents = args.register
        if 'none' in agents and len(agents) != 1:
            p.error('--register none cannot be combined with agents')
        if 'all' in agents:
            agents = ['codex','claude','gemini','cursor','grok']
        aliases = sorted({base / DISCOVERY[a] / NAME for a in agents if a != 'none'})
        # Preflight EVERY destination before touching any existing installation.
        for path in [target, *aliases]:
            if path.resolve() == SOURCE.resolve():
                continue
            if path.exists() or path.is_symlink():
                if (not path.is_dir() or inventory(path) != inventory(SOURCE)) and not args.update:
                    raise FileExistsError(f'Existing different skill: {path}. No installation changes made.')
        results = [{'path':str(target),'action':place(SOURCE,target,args.mode,args.update)}]
        for alias in aliases:
            if alias.absolute() == target.absolute():
                continue
            results.append({'path':str(alias),'action':place(target,alias,'symlink',args.update)})
        print(json.dumps({'skill':NAME,'destination':str(target),'registrations':results,
                          'note':'Reload/restart your agent and confirm the skill appears. Runtime tools are installed separately.'},indent=2))
        return 0
    except (ValueError, FileExistsError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
