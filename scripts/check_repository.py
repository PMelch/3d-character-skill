#!/usr/bin/env python3
"""Dependency-free checks for distributable skill structure and accidental local payloads."""
from __future__ import annotations
import ast
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
SKILL=ROOT/'skills/game-character-workflow'
BANNED={'.glb','.gltf','.blend','.obj','.safetensors','.ckpt','.pt','.pth','.npz','.pyc','.pem','.key'}


def check(root=ROOT):
    errors=[]
    skill=root/'skills/game-character-workflow'
    text=(skill/'SKILL.md').read_text(encoding='utf-8')
    if not text.startswith('---\n'):
        errors.append('Missing YAML frontmatter')
    else:
        metadata=dict(line.split(':',1) for line in text.split('---',2)[1].strip().splitlines() if ':' in line)
        metadata={key:value.strip() for key,value in metadata.items()}
        for key,value in metadata.items():
            if ': ' in value and not value.startswith(('\"', "'", '|', '>')):
                errors.append(f'Quote YAML scalar containing a colon: {key}')
        if metadata.get('name')!=skill.name:errors.append('Skill name must match parent directory')
        if not 0<len(metadata.get('description',''))<=1024:errors.append('Invalid description')
        if len(metadata.get('compatibility',''))>500:errors.append('Compatibility too long')
    for path in root.rglob('*'):
        if not path.is_file() or '.git' in path.parts or '__pycache__' in path.parts:
            continue
        relative=path.relative_to(root)
        if path.suffix in BANNED or path.name in ('.DS_Store','.env'):
            errors.append(f'Local/binary payload: {relative}');continue
        if path.stat().st_size>2*1024*1024:errors.append(f'Unexpected large file: {relative}')
        try:content=path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            errors.append(f'Non-text payload: {relative}');continue
        if re.search(r'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----',content):
            errors.append(f'Private key: {relative}')
        if re.search(r'\bhf_[A-Za-z0-9]{20,}\b',content):errors.append(f'Possible HF token: {relative}')
        if ('/'+'Users/') in content or ('/'+'home/'+'pmelchart') in content:errors.append(f'Personal absolute path: {relative}')
        if path.suffix=='.py':
            try:ast.parse(content,filename=str(relative))
            except SyntaxError as exc:errors.append(str(exc))
        if path.suffix=='.md':
            for link in re.findall(r'\]\(([^\s)]+)(?:\s+[^)]*)?\)',content):
                link=link.split('#',1)[0]
                if not link or '://' in link or link.startswith(('#','mailto:','data:')):continue
                if not (path.parent/link).exists():errors.append(f'Broken link: {relative}: {link}')
    for relative in ['README.md','AGENTS.md','LICENSE','THIRD_PARTY.md',
                     'scripts/install_skill.py','skills/game-character-workflow/references/setup.md']:
        if not (root/relative).is_file():errors.append(f'Missing required file: {relative}')
    return errors


if __name__=='__main__':
    failures=check()
    if failures:
        print('\n'.join(failures),file=sys.stderr);raise SystemExit(1)
    print('Repository checks passed: skill metadata, Python syntax, local links and distributable content.')
