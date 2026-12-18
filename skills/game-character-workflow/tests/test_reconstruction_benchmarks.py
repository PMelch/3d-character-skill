"""Contract tests; fake worker processes do not claim model inference validation."""
import copy
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import benchmark_reconstruction as bench
import run_reconstruction_backend as worker
from reconstruction_backends import BACKENDS, backend_environment, digest, effective_settings, platform_blocker


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        from PIL import Image
        for view in ('front','left','right','back'):
            im=Image.new('RGBA',(16,16)); im.paste((50,100,200,255),(4,2,12,14)); im.save(self.root / f'{view}.png')
        self.suite = {'version':1, 'seeds':[42,123], 'repetitions':2,
                      'backends':[{'id':'hunyuan21','tool_home':'tools/hy'},
                                  {'id':'trellis2mlx','tool_home':'tools/mlx'}],
                      'cases':[{'id':'cube','category':'hard_surface','reference_provenance':'observed front; hidden details inferred',
                                'inputs':{'front':'front.png'}}]}

    def tearDown(self):
        self.temp.cleanup()

    def test_equal_source_hashes_across_backends_and_unique_runs(self):
        jobs=bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')
        self.assertEqual(len(jobs),8)
        self.assertEqual(len({j['output'] for j in jobs}),8)
        self.assertEqual({j['input_sha256']['front'] for j in jobs},{digest(self.root/'front.png')})

    def test_multiview_is_not_silently_substituted(self):
        self.suite['backends']=[{'id':'hunyuan2mv','tool_home':'tools/mv'}]
        job=bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')[0]
        self.assertIn('requires inputs',job['blocked_reason'])
        self.assertEqual(job['input_mode'],'multiview')

    def test_missing_image_rejected_before_output(self):
        self.suite['cases'][0]['inputs']['front']='missing.png'
        with self.assertRaisesRegex(ValueError,'Missing'):
            bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')
        self.assertFalse((self.root/'runs').exists())

    def test_no_fake_pbr_for_hunyuan(self):
        self.suite['track']='native-pbr'
        job=bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')[0]
        self.assertIn('does not implement',job['blocked_reason'])

    def test_settings_validate_and_reject_silent_noops(self):
        with self.assertRaises(ValueError):
            effective_settings('hunyuan21',{'texture_size':1024})
        with self.assertRaises(ValueError):
            effective_settings('trellis2mlx',{'steps':0})
        with self.assertRaises(ValueError):
            effective_settings('trellis2',{'pipeline_type':'768'})

    def test_invalid_identifiers_and_duplicate_seeds(self):
        for case in ('../escape','name/child'):
            suite=copy.deepcopy(self.suite);suite['cases'][0]['id']=case
            path=self.root/'suite.json';path.write_text(json.dumps(suite))
            with self.assertRaises(ValueError):bench.load_suite(path)
        self.suite['seeds']=[42,42]
        path=self.root/'suite.json';path.write_text(json.dumps(self.suite))
        with self.assertRaises(ValueError):bench.load_suite(path)

    def test_native_mlx_geometry_stops_before_texture_and_uses_checkpoint(self):
        job=bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')[2]
        job.update(backend='trellis2mlx',settings=effective_settings('trellis2mlx',{}))
        args=worker.mlx_arguments(job,self.root/'run')
        self.assertIn('--no-cascade',args)
        self.assertEqual(args[args.index('--stop-after-stage')+1],'mesh_raw')
        self.assertIn('--save-checkpoints',args)
        job['track']='native-pbr'
        self.assertNotIn('--stop-after-stage',worker.mlx_arguments(job,self.root/'run'))

    def test_failed_or_blocked_run_has_no_zero_measurements(self):
        job=bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')[0]
        summary=bench.summarize([{'job':job,'status':'blocked'}])[0]
        self.assertIsNone(summary['median_active_seconds'])
        self.assertIsNone(summary['median_triangles'])
        self.assertEqual(summary['completed'],0)
        self.assertIsNone(summary['recommendation'])

    def test_failures_count_in_same_category_as_success(self):
        job=bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')[0]
        results=[{'job':job,'status':'complete','active_seconds':10,'raw_mesh':{'triangles':12},
                  'measurement_scope':'shape'}, {'job':job,'status':'failed'}]
        summaries=bench.summarize(results)
        self.assertEqual(len(summaries),1)
        self.assertEqual(summaries[0]['attempts'],2)
        self.assertEqual(summaries[0]['completed'],1)
        self.assertEqual(summaries[0]['median_active_seconds'],10)

    def test_backend_cache_preserves_existing_login_path(self):
        with patch.dict('os.environ',{'HF_HOME':str(self.root/'auth')},clear=True):
            env=backend_environment(self.root/'backend')
        self.assertEqual(env['HF_TOKEN_PATH'],str(self.root/'auth/token'))
        self.assertEqual(env['HF_HOME'],str(self.root/'backend/cache/huggingface'))

    def test_chunked_attention_preserves_context_and_masks(self):
        import torch
        torch.manual_seed(7)
        q=torch.randn(1,2,9,16);k=torch.randn(1,2,13,16);v=torch.randn(1,2,13,16)
        native=torch.nn.functional.scaled_dot_product_attention
        bounded=worker.chunked_sdpa(native,torch,3,force_math=True)
        torch.testing.assert_close(bounded(q,k,v),native(q,k,v),rtol=1e-5,atol=1e-6)
        mask=torch.ones(9,13,dtype=torch.bool);mask[:,4:8]=False
        torch.testing.assert_close(bounded(q,k,v,attn_mask=mask),native(q,k,v,attn_mask=mask))

    def test_sdpa_promotes_inputs_and_restores_dtype(self):
        import torch
        torch.manual_seed(42)
        native=torch.nn.functional.scaled_dot_product_attention
        calls=[]
        def verify(q,k,v,**kwargs):
            calls.append(q.size(-2))
            for value in (q,k,v):
                self.assertEqual(value.dtype,torch.float32)
            if 'attn_mask' in kwargs:
                self.assertEqual(kwargs['attn_mask'].dtype,torch.float32)
            return native(q,k,v,**kwargs)
        bounded=worker.chunked_sdpa(verify,torch,3,force_math=True,upcast=True)
        for dtype in (torch.float16,torch.bfloat16):
            q,k,v=[torch.randn(2,n,2,16).transpose(1,2).to(dtype) for n in (7,9,9)]
            for mask in (None,torch.randn(7,9,dtype=dtype)):
                args={} if mask is None else {'attn_mask':mask}
                ref=native(q.float(),k.float(),v.float(),attn_mask=None if mask is None else mask.float())
                actual=bounded(q,k,v,**args)
                self.assertEqual(actual.dtype,dtype)
                torch.testing.assert_close(actual,ref.to(dtype))
        self.assertEqual(calls,[3,3,1,7]*2)

    def test_mesh_metrics_on_real_geometry(self):
        import trimesh
        metrics=worker.mesh_metrics(trimesh.creation.box())
        self.assertEqual(metrics['triangles'],12)
        self.assertTrue(metrics['watertight'])
        self.assertEqual(metrics['connected_components'],1)

    def fake_worker(self, code):
        tools=self.root/'tools/hy/venv/bin';tools.mkdir(parents=True)
        (tools/'python').symlink_to(sys.executable)
        script=self.root/'fake.py';script.write_text(code)
        job=bench.plan_jobs(self.suite,self.root,self.root/'runs',self.root/'lock')[0]
        job['blocked_reason']=None
        return job,script

    def test_real_runner_writes_csv_and_failure_summary(self):
        self.suite['seeds']=[42]
        self.suite['repetitions']=1
        self.suite['backends']=self.suite['backends'][:1]
        suite=self.root/'suite.json';suite.write_text(json.dumps(self.suite))
        output=self.root/'runs'
        process=subprocess.run([sys.executable,str(Path(bench.__file__)), '--suite',str(suite),
                                '--output',str(output),'--execute'],capture_output=True,text=True)
        self.assertEqual(process.returncode,1,process.stderr)
        self.assertTrue((output/'results.csv').is_file())
        summary=json.loads((output/'summary.json').read_text())[0]
        self.assertEqual(summary['statuses'],{'blocked':1})
        self.assertIsNone(summary['median_active_seconds'])
        previous=(output/'plan.json').read_bytes()
        rerun=subprocess.run([sys.executable,str(Path(bench.__file__)), '--suite',str(suite),
                              '--output',str(output),'--execute'],capture_output=True,text=True)
        self.assertNotEqual(rerun.returncode,0)
        self.assertEqual((output/'plan.json').read_bytes(),previous)

    def test_worker_crash_reported_without_success(self):
        job,script=self.fake_worker('raise SystemExit(7)')
        with patch.object(bench,'SCRIPT',script):result=bench.run_job(job,10)
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['worker_returncode'],7)
        self.assertTrue((Path(job['output'])/'worker.log').exists())

    def test_timeout_terminates_worker_and_writes_report(self):
        job,script=self.fake_worker('import time; time.sleep(20)')
        with patch.object(bench,'SCRIPT',script):result=bench.run_job(job,0.1)
        self.assertEqual(result['status'],'timeout')
        self.assertEqual(json.loads((Path(job['output'])/'run.json').read_text())['status'],'timeout')


if __name__=='__main__':
    unittest.main()
