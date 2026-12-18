import ast
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'skills/game-character-workflow/scripts'))
import install_skill as installer
import setup_environment as setup
import check_repository


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.source=self.root/'source';self.source.mkdir()
        (self.source/'SKILL.md').write_text('test skill')
        (self.source/'scripts').mkdir();(self.source/'scripts/helper.py').write_text('print(1)')
    def tearDown(self):self.temp.cleanup()

    def test_interactive_menu_keeps_all_three_requested_paths(self):
        self.assertEqual(list(installer.LAYOUTS.values()),['.agent/skills','.claude/skills','.config/ai-skills'])
        for answer,expected in [('1','agent'),('2','claude'),('3','ai-skills')]:
            with patch('sys.stdin.isatty',return_value=True),patch('builtins.input',return_value=answer),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(installer.prompt_destination(),expected)

    def test_noninteractive_prompt_requires_explicit_target(self):
        with patch('sys.stdin.isatty',return_value=False),self.assertRaises(ValueError):
            installer.prompt_destination()

    def test_copy_contains_helpers_and_ignores_cache(self):
        (self.source/'__pycache__').mkdir();(self.source/'__pycache__/x.pyc').write_bytes(b'cache')
        target=self.root/'installed'
        self.assertEqual(installer.place(self.source,target),'copied')
        self.assertTrue((target/'scripts/helper.py').is_file())
        self.assertFalse((target/'__pycache__').exists())
        self.assertEqual(installer.place(self.source,target),'unchanged')

    def test_existing_different_skill_is_preserved(self):
        target=self.root/'installed';target.mkdir();(target/'SKILL.md').write_text('user work')
        with self.assertRaises(FileExistsError):installer.place(self.source,target)
        self.assertEqual((target/'SKILL.md').read_text(),'user work')

    def test_update_retains_backup(self):
        target=self.root/'installed';target.mkdir();(target/'SKILL.md').write_text('old skill')
        installer.place(self.source,target,update=True)
        backups=list(self.root.glob('installed.backup-*'))
        self.assertEqual(len(backups),1)
        self.assertEqual((backups[0]/'SKILL.md').read_text(),'old skill')
        self.assertEqual((target/'SKILL.md').read_text(),'test skill')

    def test_discovery_for_all_clients_and_grok_cli(self):
        with patch.object(installer,'SOURCE',self.source),contextlib.redirect_stdout(io.StringIO()):
            installer.main(['--layout','agent','--scope','project','--project',str(self.root)])
        for path in ['.agent/skills','.agents/skills','.claude/skills']:
            self.assertTrue((self.root/path/installer.NAME/'SKILL.md').is_file())
        self.assertEqual(installer.inventory(self.root/'.agent/skills'/installer.NAME),installer.inventory(self.root/'.agents/skills'/installer.NAME))
        with patch.object(installer,'SOURCE',self.source),contextlib.redirect_stdout(io.StringIO()):
            installer.main(['--layout','agent','--scope','project','--project',str(self.root),'--register','grok-cli'])
        self.assertTrue((self.root/'.grok/skills'/installer.NAME/'SKILL.md').is_file())

    def test_collision_preflight_has_no_partial_install(self):
        conflict=self.root/'.claude/skills'/installer.NAME;conflict.mkdir(parents=True)
        (conflict/'SKILL.md').write_text('private changes')
        with patch.object(installer,'SOURCE',self.source),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            installer.main(['--layout','agent','--scope','project','--project',str(self.root)])
        self.assertFalse((self.root/'.agent/skills'/installer.NAME).exists())
        self.assertFalse((self.root/'.agents/skills'/installer.NAME).exists())

    def test_none_does_not_create_discovery_aliases(self):
        with patch.object(installer,'SOURCE',self.source),contextlib.redirect_stdout(io.StringIO()):
            installer.main(['--target',str(self.root/'chosen'),'--scope','project','--project',str(self.root),'--register','none'])
        self.assertTrue((self.root/'chosen'/installer.NAME/'SKILL.md').is_file())
        self.assertFalse((self.root/'.agents').exists())

    def test_symlink_permission_failure_falls_back_to_copy(self):
        with patch.object(Path,'symlink_to',side_effect=OSError('not permitted')):
            action=installer.place(self.source,self.root/'target',mode='symlink')
        self.assertEqual(action,'copied')

    def test_recursive_destination_rejected(self):
        with self.assertRaises(ValueError):installer.place(self.source,self.source/'nested')


class SetupTests(unittest.TestCase):
    def test_doctor_does_not_launch_installers(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(setup.platform,'system',return_value='Darwin'),patch.object(setup.platform,'machine',return_value='arm64'),patch.object(setup.subprocess,'run',side_effect=AssertionError('unexpected installer process')):
            report=setup.doctor(Path(temp))
        self.assertIn('Inventory only',report['scope'])
        self.assertFalse(any(value['python_exists'] for value in report['backends'].values()))

    @unittest.skipIf(os.name=='nt','POSIX inference installers are not qualified on native Windows')
    def test_runtime_only_is_forwarded_to_legacy_and_new_installers(self):
        with patch.object(setup,'platform_blocker',return_value=None):
            for backend in ('hunyuan2mv','hunyuan21','trellis2mlx'):
                command=setup.command_for(backend,Path('/tmp/tools'),True)
                self.assertIn('--skip-weights',command)
                self.assertEqual('--backend' in command,backend!='hunyuan2mv')

    @unittest.skipIf(os.name=='nt','Native Windows is rejected by an earlier platform check')
    def test_wrong_platform_refuses_before_launch(self):
        with patch.object(setup,'platform_blocker',return_value='no CUDA here'),self.assertRaisesRegex(ValueError,'no CUDA'):
            setup.command_for('trellis2',Path('/tmp/tools'))

    def test_embedded_runtime_programs_parse(self):
        for code in (setup.AUTH_CODE,setup.VERIFY_CODE,setup.PROBE_CODE):ast.parse(code)

    def test_missing_runtime_explains_required_action(self):
        with tempfile.TemporaryDirectory() as temp,self.assertRaisesRegex(ValueError,'Install the runtime first'):
            setup.runtime_command('hunyuan21',Path(temp),'print(1)')

    def test_repository_decoding_ignores_windows_system_encoding(self):
        original=Path.read_text
        def windows_default(path,encoding=None,errors=None):
            return original(path,encoding=encoding or 'cp1252',errors=errors)
        with patch.object(Path,'read_text',windows_default):
            self.assertEqual(check_repository.check(),[])

    def test_packaged_repository(self):
        self.assertEqual(check_repository.check(),[])


if __name__=='__main__':unittest.main()
