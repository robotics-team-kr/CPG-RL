"""Evaluation-only integration tests with temporary, committed fixture drivers."""
import copy
import itertools
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import research_eval as ev
from tools import research_loop as loop


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / "root"
        self.root.mkdir()
        self.tree = self.root.parent / "driver"
        (self.root / "tools").mkdir()
        self.script = self.root / "tools/fixture_eval.py"
        self.script.write_text(
            "import json,sys\nfrom pathlib import Path\n"
            "if sys.argv[-1] == 'stop': print('I1_STOP protocol decision required'); sys.exit(1)\n"
            "run,output=sys.argv[1:]; f=Path(output); f.parent.mkdir(parents=True,exist_ok=True)\n"
            "if f.exists(): raise RuntimeError('unexpected relaunch')\n"
            "rows=[dict(seed=s,metric='test',value=s,control=1,passed=True) for s in [3,4,5]]\n"
            "f.write_text(json.dumps(dict(run_id=run,verdict='goal',results=rows)))\n"
            "print('FIXTURE_DONE',run)\n")
        self.run_git("init", "-q")
        self.run_git("add", ".")
        self.run_git("-c", "user.name=fixture", "-c", "user.email=fixture@invalid",
                     "commit", "-qm", "fixture")
        self.run_git("worktree", "add", "--detach", "-q", str(self.tree), "HEAD")
        head = self.run_git("rev-parse", "HEAD").strip()
        item = self.root / "approval.json"
        item.write_text("approved fixture")
        self.g = dict(mode="evaluation", approved=True, run="fixture-evaluation", idea="fixture",
                      commit=head, decision=ev.pin(self.root, item), card=ev.pin(self.root, item), inputs=[],
                      seeds=[3, 4, 5], evaluation=dict(format="seed_reports", argv=["{run}", "{output}"],
                              marker="FIXTURE_DONE {run}", output="screen/result.json",
                              driver=dict(worktree="../driver", commit=head, path="tools/fixture_eval.py",
                                          sha256=ev.digest(self.script))))
        self.d = self.root / "runs/.research-loop/fixture-evaluation"
        self.d.mkdir(parents=True)
        patcher = patch.object(loop, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True)

    def test_native_no_training_with_replay_and_lost_receipt(self):
        event = ev.execute(self.root, self.d, self.g, loop.once)
        self.assertEqual((event["step"], event["seeds"], event["verdict"]), (0, [3, 4, 5], "goal"))
        raw = self.root / event["raw"]["path"]
        self.assertEqual(ev.digest(raw), event["raw"]["sha256"])
        receipt = json.loads((self.root / event["comparisons"][0]["path"]).read_text())
        self.assertEqual((receipt["source"], receipt["run_id"], receipt["seed"]), (event["raw"], self.g["run"], 3))
        (self.d / "evaluation/screen.exit").unlink()
        self.assertEqual(ev.execute(self.root, self.d, self.g, loop.once), event)
        raw.write_text(raw.read_text().replace('"control": 1', '"control": 2'))
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            ev.execute(self.root, self.d, self.g, loop.once)

    def test_refuses_unclaimed_output_and_incomplete_native_evidence(self):
        output = self.root / "runs/fixture-evaluation/screen/result.json"
        output.parent.mkdir(parents=True)
        output.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unclaimed"):
            ev.execute(self.root, self.d, self.g, loop.once)
        output.unlink()
        self.g["evaluation"]["marker"] = "WRONG_DONE {run}"
        with self.assertRaisesRegex(ValueError, "SCREEN incomplete"):
            ev.execute(self.root, self.d, self.g, loop.once)
        with self.assertRaisesRegex(ValueError, "SCREEN incomplete"):
            ev.execute(self.root, self.d, self.g, loop.once)
        rows = json.loads(output.read_text())
        rows["results"].append(rows["results"][0])
        with self.assertRaisesRegex(ValueError, "seed/run mismatch"):
            ev.seed_results(self.g, rows)

    def test_i1_stop_remains_a_protocol_hold_on_restart(self):
        self.g["evaluation"]["argv"].append("stop")
        with self.assertRaisesRegex(ValueError, "Native I1_STOP"):
            ev.execute(self.root, self.d, self.g, loop.once)
        log = self.d / "evaluation/screen.log"
        original = log.stat().st_mtime_ns
        with self.assertRaisesRegex(ValueError, "Native I1_STOP"):
            ev.execute(self.root, self.d, self.g, loop.once)
        self.assertEqual(log.stat().st_mtime_ns, original)
        self.assertFalse((self.d / "evaluation/result.json").exists())

    def test_unknown_worktree_dirty_driver_and_absent_authorization(self):
        for field, value in (("worktree", ".."), ("commit", "0" * 40), ("path", "/tmp/escape.py")):
            changed = copy.deepcopy(self.g)
            changed["evaluation"]["driver"][field] = value
            with self.assertRaises((ValueError, OSError)):
                ev.validate(self.root, changed)
        edited = self.tree / self.g["evaluation"]["driver"]["path"]
        edited.write_text("pass")
        self.g["evaluation"]["driver"]["sha256"] = ev.digest(edited)
        with self.assertRaisesRegex(ValueError, "approved commit"):
            ev.validate(self.root, self.g)
        self.g["approved"] = False
        with self.assertRaisesRegex(ValueError, "Invalid evaluation"):
            ev.validate(self.root, self.g)

    def test_i1_native_grid_and_reference_with_no_scientific_inference(self):
        driver = self.g["evaluation"]["driver"]
        self.g.update(idea="I1-tension", run="I1-tension-" + driver["commit"][:12], seeds=[40, 41, 42])
        reference_path = self.root / "runs" / self.g["run"] / "smoke/reference.json"
        reference_path.parent.mkdir(parents=True)
        scenarios = self.root / "configs/coop_energy_scenarios.json"
        scenarios.parent.mkdir()
        names = ["flat_walk", "flat_trot", "irregular_trot", "raised_step_trot", "lowered_step_walk",
                 "slippery_trot", "lateral_push_trot"]
        scenarios.write_text(json.dumps({"scenarios": [dict(id=name, terrain_seed=i) for i, name in enumerate(names)]}))
        config = self.root / "frozen/run_config.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"contract": {"sim_dt": .001, "decimation": 10}}))
        provenance = dict(runtime_commit=self.g["commit"], driver_commit=driver["commit"], driver_sha256=driver["sha256"],
                          runtime_source_sha256="synthetic", inputs={"configs/coop_energy_scenarios.json": ev.digest(scenarios),
                                                                   "frozen/run_config.json": ev.digest(config)})
        reference = dict(reference=.019, updates=0, provenance=provenance)
        reference_path.write_text(json.dumps(reference))
        self.g["inputs"] = [ev.pin(self.root, scenarios), ev.pin(self.root, reference_path), ev.pin(self.root, config)]
        cells = [dict(clearance_floor_m=h, scenario=names[i], terrain_seed=i, rollout_seed=s, episodes=1, steps=2,
                      completed=True, failure=False, timeout=False, energy_pos=h*100, task_rate=1., energy_rate=2., task_sum=2.,
                      energy_cost_sum=4., cot=.5)
                 for h, i, s in itertools.product((.05, .07, .09), range(7), self.g["seeds"])]
        for cell in cells:
            height, scenario, seed = cell["clearance_floor_m"], cell["scenario"], cell["rollout_seed"]
            native_dir = reference_path.parent.parent / "screen" / f"f{round(height*100):02d}-{scenario}-s{seed}"
            native_dir.mkdir(parents=True)
            (native_dir / "cell.json").write_text(json.dumps(cell))
            manifest = dict(code_commit=self.g["commit"], source_sha256="synthetic",
                            scenarios={"scenarios": [dict(id=scenario, seed=seed, terrain_seed=cell["terrain_seed"])]})
            (native_dir / "eval_manifest.json").write_text(json.dumps(manifest))
            (native_dir / "metrics_per_episode.csv").write_text(
                "scenario,scenario_seed,energy_pos,completed,failure,timeout,duration,progress,cot\n"
                f"{scenario},{seed},{cell['energy_pos']},True,False,False,0.02,4,0.5\n")
        raw = dict(reference=reference, provenance=provenance, cells=cells)
        rows, verdict, count = ev.i1_results(self.root, self.g, raw)
        self.assertEqual((verdict, count, len(rows)), ("review", 63, 3))
        self.assertEqual((rows[0]["value"], rows[0]["control"]), (9, 5))
        self.assertTrue(all("passed" not in row for row in rows))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ev.i1_results(self.root, self.g, dict(raw, cells=[*cells[:-1], cells[0]]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            ev.i1_results(self.root, self.g, dict(raw, cells=cells[:-1]))
        with self.assertRaisesRegex(ValueError, "reference"):
            ev.i1_results(self.root, self.g, dict(raw, reference={}))

        # Alter both JSON copies in lockstep; the independently published native CSV still exposes the change.
        first = cells[0]
        first_cell = reference_path.parent.parent / "screen/f05-flat_walk-s40/cell.json"
        for changes, reason in (({"completed": False}, "episode mismatch"), ({"failure": True}, "episode mismatch"),
                                ({"timeout": True}, "episode mismatch"), ({"cot": .4}, "episode mismatch"),
                                ({"steps": 1, "task_sum": 1., "energy_cost_sum": 2.}, "episode mismatch"),
                                ({"task_rate": .5}, "Invalid"), ({"energy_cost_sum": 8.}, "Invalid")):
            with self.subTest(changes=changes):
                altered = {**first, **changes}
                first_cell.write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, reason):
                    ev.i1_results(self.root, self.g, dict(raw, cells=[altered, *cells[1:]]))
        failed = {**first, "completed": False, "failure": True, "cot": None}
        first_cell.write_text(json.dumps(failed))
        csv_path = first_cell.parent / "metrics_per_episode.csv"
        header = "scenario,scenario_seed,energy_pos,completed,failure,timeout,duration,progress,cot,task_rate\n"
        episode = "flat_walk,40,5,False,True,False,0.02,0.3,nan,"
        csv_path.write_text(header + episode + "1.0\n")
        self.assertEqual(ev.i1_results(self.root, self.g, dict(raw, cells=[failed, *cells[1:]]))[2], 63)
        csv_path.write_text(header + episode + "2.0\n")
        with self.assertRaisesRegex(ValueError, "task_rate differs"):
            ev.i1_results(self.root, self.g, dict(raw, cells=[failed, *cells[1:]]))
