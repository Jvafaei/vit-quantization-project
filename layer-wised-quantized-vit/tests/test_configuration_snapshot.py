import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from vit_quantization.configuration_snapshot import archive_configuration, read_run_configuration, parse_configuration
from vit_quantization.training_configuration import load_training_configuration

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.project = self.root/'project'
        self.project.mkdir()
        self.source = self.project/'quantization-configurations'
        self.run = self.root/'run'
        self.snapshot = self.run/self.source.name
        self.config = parse_configuration((ROOT/'quantization-configurations').read_text())
        self.config['data']['dataset_root'] = 'images'
        self.config['runtime'].update(output_directory='auto',device='cpu',num_workers=0,use_amp=False)
        if 'layerwise' in self.config:
            self.config['layerwise']['targets_root'] = 'teacher-targets'
        lines = json.dumps(self.config,indent=2).splitlines()
        self.data = ('\n'.join(line+'  // configuration setting' if line.lstrip().startswith('"') else line
                               for line in lines)+'\n').encode()
        self.source.write_bytes(self.data)
        self.environment = dict(VIT_OUTPUT_DIR=str(self.run),VIT_PROJECT_DIR=str(self.project),VIT_NUM_WORKERS='0')

    def test_full_line_comments_preserve_string_contents_and_error_lines(self):
        values = {'url': 'https://example.test/a//b', 'literal': '// keep this value',
                  'path': 'C:\\datasets\\images', 'enabled': True}
        text = '// Header comment\n{\n' + ',\n'.join(
            '  // Possible values for '+key+'\n  '+json.dumps(key)+': '+json.dumps(value)
            for key,value in values.items()) + '\n}\n'
        self.assertEqual(parse_configuration(text),values)
        items = list(values.items())
        inline = '{\n'+'\n'.join('  '+json.dumps(key)+': '+json.dumps(value)
            + (',' if index < len(items)-1 else '')+'  // choices for '+key
            for index,(key,value) in enumerate(items))+'\n}'
        self.assertEqual(parse_configuration(inline),values)
        self.assertEqual(parse_configuration('{"escaped": "quote \\\" // inside"} // outside'),
                         {'escaped': 'quote " // inside'})
        self.assertEqual(parse_configuration(b'\xef\xbb\xbf'+text.encode()),values)
        with self.assertRaises(json.JSONDecodeError) as error:
            parse_configuration('{\n// comment\n"enabled": true,\n"invalid": invalid\n}')
        self.assertEqual(error.exception.lineno,4)

    def pin(self):
        archive_configuration(self.snapshot,self.data)
        self.environment.update(VIT_CONFIGURATION_FILE=str(self.snapshot),
            VIT_CONFIGURATION_SHA256=hashlib.sha256(self.data).hexdigest(),
            VIT_CONFIGURATION_BASE_DIR=str(self.project))

    def test_live_edits_do_not_change_run_and_relative_paths_stay_at_project(self):
        self.pin()
        before = self.snapshot.stat().st_mtime_ns
        self.source.write_text('{"edited_live_configuration":true}')
        with patch.dict(os.environ,self.environment,clear=True):
            first=load_training_configuration(self.source)
            second=load_training_configuration(self.source)
        self.assertEqual(first['argv'],second['argv'])
        self.assertEqual(first['training']['epochs'],self.config['training']['epochs'])
        self.assertEqual(first['dataset_root'],(self.project/'images').resolve())
        self.assertEqual(first['training']['output_dir'],self.run/'Results')
        if 'layerwise' in self.config:
            self.assertEqual(first['training']['layerwise']['targets_root'],(self.project/'teacher-targets').resolve())
            self.assertEqual(first['training']['layerwise']['training_mode'],self.config['layerwise']['training_mode'])
        self.assertEqual(self.snapshot.read_bytes(),self.data)
        self.assertEqual(self.snapshot.stat().st_mtime_ns,before)

    def test_modified_snapshot_fails_checksum_before_loading(self):
        self.pin()
        changed=copy.deepcopy(self.config)
        changed['training']['epochs']+=1
        altered=json.dumps(changed).encode()
        self.snapshot.write_bytes(altered)
        with patch.dict(os.environ,self.environment,clear=True):
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                load_training_configuration(self.source)
        self.assertEqual(self.snapshot.read_bytes(),altered)

    def test_loader_refuses_to_overwrite_a_different_existing_archive(self):
        with patch.dict(os.environ,self.environment,clear=True):
            load_training_configuration(self.source)
            changed=copy.deepcopy(self.config)
            changed['training']['epochs']+=1
            self.source.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'snapshot differs'):
                load_training_configuration(self.source)
        self.assertEqual(self.snapshot.read_bytes(),self.data)

    def test_failed_archive_publish_does_not_leave_partial_snapshot(self):
        with patch.object(Path,'replace',side_effect=OSError('simulated filesystem failure')):
            with self.assertRaises(OSError):archive_configuration(self.snapshot,self.data)
        self.assertFalse(self.snapshot.exists())
        self.assertEqual(list(self.run.iterdir()),[])
        archive_configuration(self.snapshot,self.data)
        self.assertEqual(self.snapshot.read_bytes(),self.data)

    def test_freeze_and_verify_cli_preserve_exact_bytes(self):
        command=[sys.executable,str(ROOT/'vit_quantization/configuration_snapshot.py')]
        result=subprocess.run(command+['freeze',str(self.source),str(self.snapshot)],capture_output=True,text=True,check=True)
        digest=result.stdout.strip()
        self.assertEqual(digest,hashlib.sha256(self.data).hexdigest())
        self.source.write_text('{"changed":true}')
        subprocess.run(command+['verify',str(self.snapshot),digest],capture_output=True,check=True)
        result=subprocess.run(command+['freeze',str(self.source),str(self.snapshot)],capture_output=True)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(self.snapshot.read_bytes(),self.data)

    def test_notebook_selects_pinned_config_and_retry_script_exports_it(self):
        notebook=json.loads((ROOT/'colab_quantized_inference.ipynb').read_text())
        cell=''.join(notebook['cells'][-1]['source'])
        self.assertIn("os.environ.get('VIT_CONFIGURATION_FILE', CONFIGURATION_FILE)",cell)
        script=(ROOT/'run_notebook_gpu.sh').read_text()
        self.assertIn('PROJECT_DIR VIT_CONFIGURATION_FILE VIT_CONFIGURATION_SHA256 VIT_CONFIGURATION_BASE_DIR PATH',script)
        self.assertLess(script.index('SUBMISSION_CONFIGURATION_DIR=$(mktemp -d)'),script.index('RUN_NAME=${RUN_NAME:-'))
        self.assertIn('chmod 444 "$VIT_CONFIGURATION_FILE"',script)

    def test_batch_execution_and_retry_read_snapshot_after_live_edits(self):
        bash = Path('C:/Program Files/Git/bin/bash.exe') if os.name == 'nt' else shutil.which('bash')
        if not bash or not Path(bash).exists():self.skipTest('Bash unavailable')
        self.pin()
        helpers=self.project/'vit_quantization'
        helpers.mkdir()
        shutil.copyfile(ROOT/'vit_quantization/configuration_snapshot.py',helpers/'configuration_snapshot.py')
        launcher=(ROOT/'run_notebook_gpu.sh').read_text()
        # Exercise the real execution branch with CPU stubs in an isolated fixture.
        launcher=launcher.replace('    if ! verify_cuda_runtime; then exit 1; fi','    : # CPU test fixture')
        script=self.project/'run_notebook_gpu.sh'
        script.write_text(launcher)
        (self.project/'execute_notebook.py').write_text(
            "import sys,json\nfrom pathlib import Path\n"
            "sys.path.insert(0,str(Path(__file__).parent/'vit_quantization'))\n"
            "from configuration_snapshot import read_run_configuration, parse_configuration\n"
            "path,data,base=read_run_configuration(Path(__file__).parent/'quantization-configurations')\n"
            "print('CONFIG_TEST '+json.dumps(dict(epochs=parse_configuration(data)['training']['epochs'],base=str(base))))\n")
        env=dict(os.environ,**self.environment,SLURM_JOB_ID='test',RUN_DIR=str(self.run),
                 NOTEBOOK_PYTHON=sys.executable,VIT_SETUP='0',VIT_GENERATE_LAYER_TARGETS='0')
        for attempt in (1,2):
            self.source.write_text('{"changed_live_file":'+str(attempt)+'}')
            result=subprocess.run([str(bash),str(script),'--execute'],input='',capture_output=True,text=True,env=env)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            line=next(line for line in result.stdout.splitlines() if line.startswith('CONFIG_TEST '))
            observed=json.loads(line[len('CONFIG_TEST '):])
            self.assertEqual(observed['epochs'],self.config['training']['epochs'])
            self.assertEqual(Path(observed['base']).resolve(),self.project.resolve())
        self.snapshot.write_text('{"tampered":true}')
        result=subprocess.run([str(bash),str(script),'--execute'],input='',capture_output=True,text=True,env=env)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('checksum mismatch',result.stdout+result.stderr)

    def test_teacher_generation_uses_pinned_settings_and_original_path_base(self):
        if not (ROOT/'generate_layer_targets.py').exists():
            self.skipTest('Teacher generation exists only in the isolated source folder')
        import generate_layer_targets
        self.pin()
        self.source.write_text('{"edited":true}')
        from unittest.mock import MagicMock
        images=MagicMock()
        images.__len__.return_value=2
        before=self.snapshot.stat().st_mtime_ns
        with patch.dict(os.environ,self.environment,clear=True), \
             patch('sys.argv',['generate_layer_targets.py','--configuration',str(self.source),'--device','cpu']), \
             patch('torchvision.datasets.ImageFolder',return_value=images) as image_folder, \
             patch('vit_quantization.layerwise_data.generate_model_targets') as capture:
            generate_layer_targets.main()
        self.assertEqual([call.args[0] for call in capture.call_args_list],self.config['layerwise']['generation_models'])
        expected_train=(self.project/'images'/self.config['data']['train_directory']).resolve()
        self.assertEqual(image_folder.call_args.args[0],expected_train)
        self.assertEqual(capture.call_args.args[1],expected_train)
        self.assertEqual(capture.call_args.args[2],self.project/'teacher-targets')
        self.assertEqual(self.snapshot.read_bytes(),self.data)
        self.assertEqual(self.snapshot.stat().st_mtime_ns,before)

    def test_submission_snapshots_settings_and_exports_them_to_retries(self):
        bash = Path('C:/Program Files/Git/bin/bash.exe') if os.name == 'nt' else shutil.which('bash')
        if not bash or not Path(bash).exists():self.skipTest('Bash unavailable')
        helpers=self.project/'vit_quantization'
        helpers.mkdir()
        shutil.copyfile(ROOT/'vit_quantization/configuration_snapshot.py',helpers/'configuration_snapshot.py')
        launcher=(ROOT/'run_notebook_gpu.sh').read_text()
        # Supply approval through a pipe in this fixture. sbatch is a local stub.
        launcher=launcher.replace('if [[ ! -t 0 ]]; then','if false; then')
        script=self.project/'run_notebook_gpu.sh'
        script.write_text(launcher)
        tools=self.root/'fakebin'
        tools.mkdir()
        sbatch=tools/'sbatch'
        sbatch.write_text('#!/usr/bin/env bash\nprintf "12345\\n"\n')
        sbatch.chmod(0o700)
        env=dict(os.environ)
        for key in ('SLURM_JOB_ID','RUN_NAME','SESSION_NAME','VIT_CONFIGURATION_FILE',
                    'VIT_CONFIGURATION_SHA256','VIT_CONFIGURATION_BASE_DIR'):
            env.pop(key,None)
        env.update(PATH=str(tools)+os.pathsep+env['PATH'],VIT_SETUP='0',MAX_RUN_RETRIES='0',VIT_GENERATE_LAYER_TARGETS='0')
        result=subprocess.run([str(bash),str(script),'--python',Path(sys.executable).as_posix()],
                              input=b'y\n',capture_output=True,env=env)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        runs=list((self.project/'outputs/newton').iterdir())
        self.assertEqual(len(runs),1)
        run=runs[0]
        self.assertIn(f"-{self.config['layerwise']['layer_epochs']}epochs-",run.name)
        snapshot=run/'quantization-configurations'
        self.assertEqual(snapshot.read_bytes(),self.data)
        digest=hashlib.sha256(self.data).hexdigest()
        job=(run/'Job/batch_job.sh').read_text()
        self.assertIn('export VIT_CONFIGURATION_FILE=',job)
        self.assertIn('export VIT_CONFIGURATION_BASE_DIR=',job)
        self.assertIn('export VIT_CONFIGURATION_SHA256='+digest,job)
        self.source.write_text('{"edited_after_submission":true}')
        self.assertEqual(snapshot.read_bytes(),self.data)
