import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.runtime.ports import PortMap
from tiiny_example.common.runtime.session import HmSession
from tiiny_example.image_gen.common.graph import Graph, load_graph_session


def device(names):
    model = MagicMock()
    model.get_num_inputs.return_value = len(names)
    model.get_input_name.side_effect = names.__getitem__
    model.get_num_outputs.return_value = 1
    model.get_output_name.return_value = "out"
    model.get_input_info.return_value = SimpleNamespace(shape=(1,), dtype="float32")
    model.get_dev_input.side_effect = lambda name: "buffer_" + name
    model.get_output.return_value.numpy.side_effect = lambda: model.host.copy()
    model.host = np.ones(1, dtype=np.float32)
    return model


def craft(roles):
    names = ["x", *roles]
    ports = PortMap(
        dict(
            inputs=names,
            outputs=["out"],
            graph_inputs=[("x", {})],
            capacity=1,
            layer_ports=[(role, {}) for role in roles],
        )
    )
    return CraftSession(device(names), ports)


class RuntimeTests(unittest.TestCase):
    def test_host_tensor_conversion(self):
        model = device(["x"])
        model.get_input_info.return_value = SimpleNamespace(shape=(3, 2), dtype="float16")
        model.get_output_info.return_value = SimpleNamespace(shape=(1,), dtype="float32")
        with HmSession(model) as session:
            self.assertEqual(session.input_dtype("x"), torch.float16)
            self.assertEqual(session.output_dtype("out"), torch.float32)
            value = torch.arange(6, dtype=torch.bfloat16).view(2, 3).T.requires_grad_()
            output = session.run_named({"x": value})["out"]
            array = model.set_input.call_args.args[1]
            self.assertTrue(array.flags.c_contiguous)
            np.testing.assert_array_equal(array, value.detach().half().numpy(), strict=True)
        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(output.item(), 1)

    def test_reject_non_tensor_host_inputs(self):
        session = HmSession(device(["x"]))
        for value in (np.ones(1), [1], 1):
            with self.assertRaisesRegex(TypeError, "torch.Tensor"):
                session.run_named({"x": value})
        session.model.set_input.assert_not_called()
        session.model.run.assert_not_called()

    def test_slice_conversion(self):
        model = device(["x"])
        model.get_input_info.return_value = SimpleNamespace(shape=(4,), dtype="int32")
        model.get_output_slice.return_value = np.array([2, 3], dtype=np.int32)
        session = HmSession(model)
        session.required_inputs = ("x",)
        session.set_input_slice("x", 0, 1, torch.tensor([2, 3]))
        self.assertEqual(model.set_input_slice.call_args.args[-1].dtype, np.int32)
        torch.testing.assert_close(session.get_output_slice("out", 0, 1, 2), torch.tensor([2, 3], dtype=torch.int32))

    def test_fixed_graph_validation(self):
        self.model.get_input_info.return_value = SimpleNamespace(shape=(1,), dtype="float16")
        with load_graph_session("graph.hmm", None, check_finite=True) as session:
            with self.assertRaisesRegex(ValueError, "Missing graph inputs"):
                session.run_named({"a": torch.ones(1)})
            with self.assertRaises(FloatingPointError):
                session.run_named({"a": torch.ones(1), "b": torch.tensor([1e6])})
        self.model.run.assert_not_called()

    def test_cache_order(self):
        source, target = craft("kv"), craft("vk")
        source.bind_shared_caches(target)
        target.model.set_dev_input.assert_any_call("k", "buffer_k")
        target.model.set_dev_input.assert_any_call("v", "buffer_v")

    def test_incompatible_cache(self):
        source, target = craft("kv"), craft("kx")
        with self.assertRaises(ValueError):
            source.bind_shared_caches(target)
        target.model.set_dev_input.assert_not_called()

    def setUp(self):
        self.runtime = MagicMock()
        self.runtime.load_model_info.return_value = (
            '{"input":[{"name":"a","shape":[1],"dtype":"float32"},'
            '{"name":"sdk_scratch","shape":[1],"dtype":"float32"},'
            '{"name":"b","shape":[1],"dtype":"float32"}],"output":[{"name":"out","shape":[1]}]}'
        )
        self.model = device(["a", "sdk_scratch", "b"])
        self.runtime.load.return_value = self.model
        package = self.runtime.WeightPackage.return_value
        package.__enter__.return_value = package
        modules = patch.dict("sys.modules", tiiny_runtime=self.runtime)
        modules.start()
        self.addCleanup(modules.stop)

    def test_graph_arguments_and_output_lifetime(self):
        graph = Graph("graph.hmm", "weights").load()
        self.addCleanup(graph.close)
        result = graph(torch.tensor([1]), torch.tensor([2]))[0]
        self.model.host.fill(0)
        second = graph(torch.ones(1), torch.ones(1))[0]
        self.assertEqual(second.item(), 0)
        self.assertEqual(result.item(), 1)
        self.assertEqual(self.model.set_input.call_args.args[0], "b")
        for args in (([1],), ([1], [2], [3])):
            with self.assertRaises(ValueError):
                graph(*args)
        self.assertEqual(self.model.run.call_count, 2)

    def test_failed_load_uninstalls_weights(self):
        self.runtime.load.side_effect = RuntimeError("load")
        with self.assertRaisesRegex(RuntimeError, "load"):
            Graph("graph.hmm", "weights").load()
        package = self.runtime.WeightPackage.return_value
        package.uninstall.assert_called_once()
        package.__exit__.assert_called_once()

    def test_session_owner_rollback(self):
        from tiiny_example.common.runtime.resources import SessionOwner

        manager = self.runtime.WeightManager.return_value
        owner = SessionOwner()
        with self.assertRaisesRegex(RuntimeError, "broken"), owner.loading_sessions(None):
            owner.open_session("prefill.hmm")
            raise RuntimeError("broken")
        self.model.close.assert_called_once()
        manager.close.assert_called_once()
        external = MagicMock()
        with owner.loading_sessions(external):
            owner.open_session("second.hmm")
        owner.close()
        owner.close()
        external.close.assert_not_called()
        self.assertEqual(self.model.close.call_count, 2)

    def test_shape_mismatch(self):
        with Graph("graph.hmm", "weights") as graph, self.assertRaises(ValueError):
            graph(torch.ones(2), torch.ones(1))
        self.model.run.assert_not_called()
        self.model.close.assert_called_once()

    def test_cache_validation_precedes_binding(self):
        source, target = craft("kv"), craft("kv")
        target.model.get_input_info.side_effect = lambda name: SimpleNamespace(
            shape=(2 if name == "v" else 1,), dtype="float32"
        )
        with self.assertRaises(ValueError):
            source.bind_shared_caches(target)
        target.model.set_dev_input.assert_not_called()

    def test_truncated_ports(self):
        with self.assertRaises(ValueError):
            PortMap(dict(inputs=["x"], graph_inputs=[("x", {})], layer_ports=[("k", {})], capacity=1))

    def test_anonymous_scratch(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "example_graph.strip.hmm"
            (path.parent / "ports").mkdir()
            ports = {
                "inputs": ["arg0", "arg1"],
                "outputs": ["out"],
                "graph_inputs": [["pixels", {}]],
                "scratch_shape": [1],
            }
            (path.parent / "ports/example.json").write_text(json.dumps(ports))
            self.runtime.load_model_info.return_value = json.dumps(
                {
                    "input": [dict(name=name, shape=[1], dtype="float32") for name in ports["inputs"]],
                    "output": [dict(name="out", shape=[1])],
                }
            )
            self.runtime.load.return_value = model = device(ports["inputs"])
            with Graph(path, "weights") as graph:
                self.assertEqual(graph.input_names, ("pixels",))
                graph(torch.ones(1))
            model.zero_input.assert_called_once_with("arg1")
            self.assertEqual(model.set_input.call_args.args[0], "arg0")

    def test_staged_craft_input_is_request_local(self):
        ports = PortMap(
            dict(
                inputs=["a", "b", "c"],
                outputs=["out"],
                graph_inputs=[("hidden", {})],
                shared_ports=[("layer", {}), ("layer", {})],
            )
        )
        session = CraftSession(device(ports.physical_inputs), ports)
        session.set_input("layer", torch.ones(1))
        session.forward([torch.ones(1)])
        self.assertEqual([c.args[0] for c in session.model.set_input.call_args_list], ["b", "c", "a"])
        with self.assertRaises(ValueError):
            session.forward([torch.ones(1)])
        with self.assertRaises(ValueError):
            session.forward([1, 2, 3])
        session.model.run.assert_called_once()

    def test_recurrent_buffers_rotate_after_sync(self):

        def recurrent(prefix):
            model = device(["state"])
            info = SimpleNamespace(shape=(1,), dtype="float32", mem_size=4, format=0)
            model.get_input_info.return_value = info
            model.get_output_info.return_value = info
            inputs = {"state": prefix + "-in"}
            outputs = {"out": prefix + "-out"}
            model.get_dev_input.side_effect = inputs.__getitem__
            model.get_dev_output.side_effect = outputs.__getitem__
            model.set_dev_output.side_effect = outputs.__setitem__
            model.set_dev_input.side_effect = inputs.__setitem__
            session = HmSession(model)
            session.configure_state({"state": "out"})
            return session, inputs, outputs

        pf, p_in, p_out = recurrent("prefill")
        de, d_in, d_out = recurrent("decode")
        for _ in range(2):
            pf.share_inputs(de, [("state", "state")])
            for _ in range(3):
                self.assertNotEqual(p_in["state"], p_out["out"])
                result = p_out["out"]
                pf.run()
                pf.sync()
                pf.sync()
                self.assertEqual(d_in["state"], result)
            for _ in range(3):
                self.assertNotEqual(d_in["state"], d_out["out"])
                de.run()
                de.sync()
