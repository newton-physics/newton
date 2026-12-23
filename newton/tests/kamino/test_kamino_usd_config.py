# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise Kamino's USD scene settings through the public import path."""

import math
import unittest
import warnings
from types import MappingProxyType

import newton
from newton._src.solvers.kamino.config import (
    ConstrainedDynamicsConfig,
    ConstraintStabilizationConfig,
    PADMMSolverConfig,
    SCCAPGDConfig,
    SCCSolverConfig,
)
from newton.solvers import SolverKamino
from newton.tests.unittest_utils import requires


@requires("pxr.Usd", "newton_usd_schemas")
class TestKaminoUsdConfig(unittest.TestCase):
    def _stage(self, properties="", schemas='(prepend apiSchemas = ["NewtonKaminoSceneAPI"])'):
        from pxr import Sdf, Usd

        layer = Sdf.Layer.CreateAnonymous(".usda")
        self.assertTrue(layer.ImportFromString(f'#usda 1.0\ndef PhysicsScene "Scene" {schemas}\n{{\n{properties}\n}}'))
        return Usd.Stage.Open(layer)

    def _model(self, stage):
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.add_usd(stage)
        return builder.finalize(device="cpu")

    def test_schema_only_selects_scc(self):
        """Read the composed solver and bilateral defaults from the applied API."""
        stage = self._stage(schemas='(prepend apiSchemas = ["NewtonKaminoSccSceneAPI"])')
        model = self._model(stage)
        config = SolverKamino.Config.from_model(model)
        self.assertEqual(config.dynamics_solver, "scc")
        self.assertEqual(config.scc.bilateral_solver_type, "LLTB")
        self.assertFalse(config.dynamics.preconditioning)
        self.assertEqual(SolverKamino.Config.from_model(model, dynamics_solver="padmm").dynamics_solver, "padmm")
        python_config = SCCSolverConfig(bilateral_solver_type="LDL")
        self.assertEqual(SolverKamino.Config.from_model(model, scc=python_config).scc.bilateral_solver_type, "LDL")

        solver_attr = stage.GetPrimAtPath("/Scene").GetAttribute("newton:kamino:dynamicsSolver")
        solver_attr.Set("padmm", time=1.0)
        self.assertEqual(SolverKamino.Config.from_model(self._model(stage)).dynamics_solver, "scc")
        solver_attr.Set("padmm")
        self.assertEqual(SolverKamino.Config.from_model(self._model(stage)).dynamics_solver, "padmm")

    def test_scene_api_order(self):
        """Honor the composed schema fallback and let an authored selection override it."""
        from pxr import Sdf

        stage = self._stage(schemas='(prepend apiSchemas = ["NewtonKaminoSceneAPI", "NewtonKaminoSccSceneAPI"])')
        self.assertEqual(SolverKamino.Config.from_model(self._model(stage)).dynamics_solver, "padmm")
        scene = stage.GetPrimAtPath("/Scene")
        scene.CreateAttribute("newton:kamino:dynamicsSolver", Sdf.ValueTypeNames.Token, custom=False).Set("scc")
        self.assertEqual(SolverKamino.Config.from_model(self._model(stage)).dynamics_solver, "scc")

    def test_scc_uses_compatible_dynamics_fallback(self):
        """Disable preconditioning before validating an imported SCC configuration."""
        stage = self._stage('uniform token newton:kamino:dynamicsSolver = "scc"')
        dynamics = ConstrainedDynamicsConfig(cull_unreachable_contacts=False)
        config = SolverKamino.Config.from_model(self._model(stage), dynamics=dynamics)
        self.assertEqual(config.dynamics_solver, "scc")
        self.assertFalse(config.dynamics.preconditioning)
        self.assertFalse(config.dynamics.cull_unreachable_contacts)
        self.assertTrue(dynamics.preconditioning)
        self.assertEqual(config.scc.bilateral_solver_type, "LLTBRCM")

    def test_python_selected_scc_rejects_preconditioning(self):
        """Validate an explicit Python solver selection without a USD override."""
        model = self._model(self._stage(schemas='(prepend apiSchemas = ["NewtonKaminoSccSceneAPI"])'))
        with self.assertRaisesRegex(ValueError, "preconditioning=False"):
            SolverKamino.Config.from_model(model, dynamics_solver="scc", dynamics=ConstrainedDynamicsConfig())

    def test_authored_scc_configuration(self):
        """Apply authored SCC and APGD settings below keyword overrides without mutating them."""
        stage = self._stage("""
    uniform token newton:kamino:dynamicsSolver = "scc"
    uniform bool newton:kamino:constraints:usePreconditioning = true
    uniform int newton:maxSolverIterations = 13
    uniform token newton:kamino:scc:warmstarting = "none"
    uniform token newton:kamino:scc:bilateral:numericalSolver = "lltb"
    uniform token newton:kamino:scc:unilateral:numericalSolver = "apgd"
    uniform float newton:kamino:scc:unilateral:pgs:omega = 0
    uniform float newton:kamino:scc:tolerance = 0.0002
    uniform int newton:kamino:scc:unilateral:apgd:maxIterations = 17
    uniform int newton:kamino:scc:unilateral:apgd:maxNonlinearCorrections = 3
    uniform float newton:kamino:scc:unilateral:apgd:tolerance = 0.0004
""")
        model = self._model(stage)
        with self.assertWarnsRegex(newton.NewtonWarning, "usePreconditioning"):
            config = SolverKamino.Config.from_model(model, scc={"apgd": {"max_backtracks": 12}})
        self.assertEqual(config.dynamics_solver, "scc")
        self.assertTrue(config.sparse_jacobian)
        self.assertFalse(config.dynamics.preconditioning)
        self.assertEqual(config.scc.max_alternating_iterations, 13)
        self.assertEqual(config.scc.warmstart_mode, "none")
        self.assertEqual(config.scc.bilateral_solver_type, "LLTB")
        self.assertEqual(config.scc.unilateral_solver, "apgd")
        self.assertEqual(config.scc.omega, SCCSolverConfig().omega)
        self.assertAlmostEqual(config.scc.tolerance, 2.0e-4)
        self.assertEqual(config.scc.apgd.max_iterations, 17)
        self.assertEqual(config.scc.apgd.max_nonlinear_corrections, 3)
        self.assertAlmostEqual(config.scc.apgd.tolerance, 4.0e-4)
        self.assertEqual(config.scc.apgd.max_backtracks, 12)

        # An explicit solver selection takes precedence over the authored one.
        with self.assertWarnsRegex(newton.NewtonWarning, r"dynamics_solver \(authored 'scc', keyword 'padmm'\)"):
            config = SolverKamino.Config.from_model(model, dynamics_solver="padmm")
        self.assertEqual(config.dynamics_solver, "padmm")

        # A config instance is copied, without the authored SCC settings.
        replacement = SCCSolverConfig(apgd=SCCAPGDConfig(max_iterations=41, max_backtracks=12))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", newton.NewtonWarning)
            config = SolverKamino.Config.from_model(model, scc=replacement)
        self.assertEqual(config.scc, replacement)
        self.assertEqual(config.scc.unilateral_solver, "pgs")
        self.assertEqual(config.scc.apgd.max_iterations, 41)

        # Editing the result leaves the caller's config unchanged, including its nested values.
        config.scc.apgd.max_iterations = 5
        config.scc.bilateral_solver_kwargs["block_size"] = 16
        self.assertEqual(replacement.apgd.max_iterations, 41)
        self.assertEqual(replacement.bilateral_solver_kwargs, {})

    def test_recovery_values_and_pgs_tuning(self):
        """Preserve explicit zero, false, and recovery sentinels across config merging."""
        stage = self._stage("""
    uniform token newton:kamino:dynamicsSolver = "scc"
    uniform float newton:kamino:constraints:jointRecoveryTime = -inf
    uniform float newton:kamino:constraints:limitRecoveryTime = 0
    uniform float newton:kamino:constraints:contactRecoveryTime = 0.02
    uniform float newton:kamino:constraints:jointRecoverySpeed = 0
    uniform float newton:kamino:constraints:limitRecoverySpeed = inf
    uniform bool newton:kamino:constraints:limitCompliance = false
    uniform bool newton:kamino:constraints:contactCompliance = true
    uniform token newton:kamino:scc:bilateral:numericalSolver = "lltbrcm"
    uniform float newton:kamino:scc:unilateral:pgs:omega = 1.25
    uniform int newton:kamino:scc:unilateral:pgs:sweepsPerIteration = 5
    uniform int newton:kamino:scc:unilateral:apgd:maxIterations = 0
""")
        with self.assertWarnsRegex(newton.NewtonWarning, "constraints.limit_compliance"):
            config = SolverKamino.Config.from_model(
                self._model(stage),
                constraints={"limit_compliance": True, "contact_recovery_speed": 0.75},
            )
        self.assertIsNone(config.constraints.joint_recovery_time)
        self.assertEqual(config.constraints.limit_recovery_time, 0)
        self.assertAlmostEqual(config.constraints.contact_recovery_time, 0.02)
        self.assertEqual(config.constraints.joint_recovery_speed, 0)
        self.assertEqual(config.constraints.limit_recovery_speed, math.inf)
        self.assertEqual(config.constraints.contact_recovery_speed, 0.75)
        self.assertTrue(config.constraints.limit_compliance)
        self.assertTrue(config.constraints.contact_compliance)
        self.assertEqual(config.scc.bilateral_solver_type, "LLTBRCM")
        self.assertEqual(config.scc.omega, 1.25)
        self.assertEqual(config.scc.inequality_sweeps_per_iteration, 5)

    def test_invalid_active_value(self):
        """Reject an invalid active SCC setting while ignoring SCC tuning under PADMM."""
        stage = self._stage("uniform float newton:kamino:scc:unilateral:pgs:omega = 0")
        model = self._model(stage)
        self.assertEqual(SolverKamino.Config.from_model(model).dynamics_solver, "padmm")
        with self.assertRaisesRegex(ValueError, "omega"):
            SolverKamino.Config.from_model(model, dynamics_solver="scc")

    def test_keywords_apply_without_authored_settings(self):
        """Keep keyword values when the scene authors none of the matching settings."""
        kwargs = {
            "rotation_correction": "none",
            "constraints": ConstraintStabilizationConfig(alpha=0.2, beta=0.3, gamma=0.4),
            "dynamics": ConstrainedDynamicsConfig(preconditioning=False),
            "padmm": PADMMSolverConfig(
                primal_tolerance=1.0e-3,
                dual_tolerance=2.0e-3,
                max_iterations=7,
                use_acceleration=False,
                warmstart_mode="none",
            ),
        }
        config = SolverKamino.Config.from_model(self._model(self._stage()), **kwargs)
        self.assertEqual(config.rotation_correction, "none")
        self.assertEqual(config.constraints.alpha, 0.2)
        self.assertEqual(config.constraints.beta, 0.3)
        self.assertEqual(config.constraints.gamma, 0.4)
        self.assertFalse(config.dynamics.preconditioning)
        self.assertEqual(config.padmm.primal_tolerance, 1.0e-3)
        self.assertEqual(config.padmm.dual_tolerance, 2.0e-3)
        self.assertEqual(config.padmm.max_iterations, 7)
        self.assertFalse(config.padmm.use_acceleration)
        self.assertEqual(config.padmm.warmstart_mode, "none")

    def test_keywords_override_authored_settings(self):
        """Layer keyword values over authored settings, which in turn replace the runtime defaults."""
        stage = self._stage("""
    uniform token newton:kamino:jointCorrection = "continuous"
    uniform int newton:maxSolverIterations = 11
    uniform float newton:kamino:constraints:alpha = 0.25
    uniform float newton:kamino:constraints:beta = 0.5
    uniform bool newton:kamino:constraints:usePreconditioning = false
    uniform float newton:kamino:padmm:primalTolerance = 0.001
    uniform float newton:kamino:padmm:dualTolerance = 0.002
    uniform bool newton:kamino:padmm:useAcceleration = false
    uniform token newton:kamino:padmm:warmstarting = "internal"
""")
        model = self._model(stage)

        config = SolverKamino.Config.from_model(model)
        self.assertEqual(config.rotation_correction, "continuous")
        self.assertEqual(config.padmm.max_iterations, 11)
        self.assertEqual(config.constraints.alpha, 0.25)
        self.assertEqual(config.constraints.beta, 0.5)
        self.assertEqual(config.constraints.gamma, ConstraintStabilizationConfig().gamma)
        self.assertFalse(config.dynamics.preconditioning)
        self.assertAlmostEqual(config.padmm.primal_tolerance, 1.0e-3)
        self.assertAlmostEqual(config.padmm.dual_tolerance, 2.0e-3)
        self.assertFalse(config.padmm.use_acceleration)
        self.assertEqual(config.padmm.warmstart_mode, "internal")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", newton.NewtonWarning)
            config = SolverKamino.Config.from_model(
                model,
                rotation_correction="twopi",
                constraints={"alpha": 0.125},
                dynamics={"preconditioning": True},
                padmm={"max_iterations": 3, "warmstart_mode": "none"},
            )
        self.assertEqual(len(caught), 1)
        messages = str(caught[0].message)
        for setting in (
            "rotation_correction (authored 'continuous', keyword 'twopi')",
            "constraints.alpha (authored 0.25, keyword 0.125)",
            "dynamics.preconditioning (authored False, keyword True)",
            "padmm.max_iterations (authored 11, keyword 3)",
            "padmm.warmstart_mode (authored 'internal', keyword 'none')",
        ):
            self.assertIn(setting, messages)
        self.assertNotIn("constraints.beta", messages)
        self.assertEqual(caught[0].filename, __file__)
        self.assertEqual(config.rotation_correction, "twopi")
        self.assertEqual(config.constraints.alpha, 0.125)
        self.assertEqual(config.constraints.beta, 0.5)
        self.assertTrue(config.dynamics.preconditioning)
        self.assertEqual(config.padmm.max_iterations, 3)
        self.assertEqual(config.padmm.warmstart_mode, "none")
        self.assertAlmostEqual(config.padmm.primal_tolerance, 1.0e-3)
        self.assertFalse(config.padmm.use_acceleration)

        # A config instance replaces the authored settings of its group only.
        padmm = PADMMSolverConfig(primal_tolerance=5.0e-4)
        with self.assertWarnsRegex(newton.NewtonWarning, r"padmm.primal_tolerance \(authored 0.001, keyword 0.0005\)"):
            config = SolverKamino.Config.from_model(model, padmm=padmm)
        self.assertEqual(config.padmm, padmm)
        config.padmm.rho_0 = 9.0
        self.assertEqual(padmm.rho_0, PADMMSolverConfig().rho_0)
        self.assertEqual(config.padmm.max_iterations, PADMMSolverConfig().max_iterations)
        self.assertTrue(config.padmm.use_acceleration)
        self.assertEqual(config.constraints.alpha, 0.25)

        # The sub-config entry points follow the same precedence.
        with self.assertWarnsRegex(newton.NewtonWarning, "padmm.dual_tolerance") as warning:
            padmm = PADMMSolverConfig.from_model(model, dual_tolerance=4.0e-3)
        self.assertEqual(warning.filename, __file__)
        self.assertAlmostEqual(padmm.primal_tolerance, 1.0e-3)
        self.assertEqual(padmm.dual_tolerance, 4.0e-3)

    def test_rejects_invalid_subconfig(self):
        """Reject a sub-configuration keyword that is neither a config nor a mapping."""
        model = self._model(self._stage())
        with self.assertRaisesRegex(TypeError, "padmm"):
            SolverKamino.Config.from_model(model, padmm=ConstrainedDynamicsConfig())
        with self.assertRaisesRegex(ValueError, "preconditioning=False"):
            SolverKamino.Config.from_model(model, dynamics_solver="scc", dynamics={"preconditioning": True})

    def test_no_override_warning_without_conflict(self):
        """Stay silent when a keyword matches the authored value, or the setting is not authored or not used."""
        stage = self._stage("""
    uniform int newton:maxSolverIterations = 11
    uniform float newton:kamino:constraints:alpha = 0.25
    uniform float newton:kamino:padmm:primalTolerance = 0.001
    uniform token newton:kamino:padmm:warmstarting = "internal"
""")
        model = self._model(stage)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            config = SolverKamino.Config.from_model(
                model,
                constraints={"alpha": 0.25, "beta": 0.5},
                padmm={"warmstart_mode": "internal", "primal_tolerance": 1.0e-3},
                scc=SCCSolverConfig(max_alternating_iterations=5),  # not used by PADMM
            )
        self.assertEqual(config.constraints.beta, 0.5)

    def test_override_warning_for_scc_settings(self):
        """Report authored SCC and APGD settings by field, but not the schema's bilateral fallback."""
        stage = self._stage(
            """
    uniform token newton:kamino:scc:unilateral:numericalSolver = "apgd"
    uniform int newton:kamino:scc:unilateral:apgd:maxIterations = 17
""",
            schemas='(prepend apiSchemas = ["NewtonKaminoSccSceneAPI"])',
        )
        model = self._model(stage)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", newton.NewtonWarning)
            config = SolverKamino.Config.from_model(
                model, scc={"bilateral_solver_type": "LDL", "apgd": {"max_iterations": 5, "max_backtracks": 3}}
            )
        self.assertEqual(config.scc.apgd.max_iterations, 5)
        self.assertEqual(len(caught), 1)
        message = str(caught[0].message)
        self.assertIn("scc.apgd.max_iterations (authored 17, keyword 5)", message)
        self.assertNotIn("bilateral_solver_type", message)
        self.assertNotIn("max_backtracks", message)
        self.assertEqual(caught[0].filename, __file__)

    def test_keyword_overrides_invalid_authored_apgd(self):
        """Validate nested APGD settings only after the keyword values are applied."""
        stage = self._stage(
            """
    uniform token newton:kamino:scc:unilateral:numericalSolver = "apgd"
    uniform int newton:kamino:scc:unilateral:apgd:maxIterations = 0
    uniform int newton:kamino:scc:unilateral:apgd:maxNonlinearCorrections = 3
""",
            schemas='(prepend apiSchemas = ["NewtonKaminoSccSceneAPI"])',
        )
        model = self._model(stage)
        apgd = SCCAPGDConfig(max_iterations=5)
        # A mapping keeps the other authored APGD settings; an instance replaces them.
        for name, keyword, corrections in (("mapping", {"max_iterations": 5}, 3), ("instance", apgd, 1)):
            with self.subTest(keyword=name):
                with self.assertWarnsRegex(newton.NewtonWarning, "scc.apgd.max_iterations"):
                    config = SolverKamino.Config.from_model(model, scc={"apgd": keyword})
                self.assertEqual(config.scc.apgd.max_iterations, 5)
                self.assertEqual(config.scc.apgd.max_nonlinear_corrections, corrections)
        config.scc.apgd.max_iterations = 7
        self.assertEqual(apgd.max_iterations, 5)

        for overrides in ({}, {"scc": {"apgd": {"max_backtracks": 3}}}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "max_iterations"):
                SolverKamino.Config.from_model(model, **overrides)

    def test_accepts_read_only_mappings(self):
        """Accept any mapping of fields, including nested ones and those held by a config instance."""
        model = self._model(self._stage(schemas='(prepend apiSchemas = ["NewtonKaminoSccSceneAPI"])'))
        scc = MappingProxyType({"apgd": MappingProxyType({"max_iterations": 5})})
        self.assertEqual(SolverKamino.Config.from_model(model, scc=scc).scc.apgd.max_iterations, 5)

        replacement = SCCSolverConfig(bilateral_solver_kwargs=MappingProxyType({"block_size": 16}))
        config = SolverKamino.Config.from_model(model, scc=replacement)
        self.assertEqual(config.scc.bilateral_solver_kwargs, {"block_size": 16})

    def test_keyword_overrides_invalid_authored_iteration_budget(self):
        """Apply the shared iteration budget to every solver, but reject it only for the selected one."""
        fields = {"padmm": "max_iterations", "scc": "max_alternating_iterations", "lox": "max_iterations"}
        config = SolverKamino.Config.from_model(self._model(self._stage("uniform int newton:maxSolverIterations = 7")))
        for solver, name in fields.items():
            self.assertEqual(getattr(getattr(config, solver), name), 7)

        model = self._model(self._stage("uniform int newton:maxSolverIterations = 0"))
        for solver, name in fields.items():
            with self.subTest(solver=solver):
                with self.assertWarnsRegex(newton.NewtonWarning, rf"{solver}.{name} \(authored 0, keyword 5\)"):
                    config = SolverKamino.Config.from_model(model, dynamics_solver=solver, **{solver: {name: 5}})
                self.assertEqual(getattr(getattr(config, solver), name), 5)
                with self.assertRaisesRegex(ValueError, "iterations: 0"):
                    SolverKamino.Config.from_model(model, dynamics_solver=solver)

    def test_override_warning_compares_integers_exactly(self):
        """Report integer overrides that lie within the float32 tolerance of the authored value."""
        model = self._model(self._stage("uniform int newton:maxSolverIterations = 1000000"))
        with self.assertWarnsRegex(newton.NewtonWarning, r"authored 1000000, keyword 1000001"):
            SolverKamino.Config.from_model(model, padmm={"max_iterations": 1000001})

    def test_keyword_overrides_authored_bilateral_solver(self):
        """Report an overridden factorization, and reject an unsupported one only when it applies."""
        for token in ("lltb", "unsupported"):
            with self.subTest(token=token):
                stage = self._stage(
                    f'uniform token newton:kamino:scc:bilateral:numericalSolver = "{token}"',
                    schemas='(prepend apiSchemas = ["NewtonKaminoSccSceneAPI"])',
                )
                model = self._model(stage)
                if token == "lltb":
                    with self.assertWarnsRegex(newton.NewtonWarning, "scc.bilateral_solver_type"):
                        config = SolverKamino.Config.from_model(model, scc={"bilateral_solver_type": "LDL"})
                else:
                    with self.assertRaisesRegex(ValueError, "numericalSolver"):
                        SolverKamino.Config.from_model(model)
                    config = SolverKamino.Config.from_model(model, scc={"bilateral_solver_type": "LDL"})
                self.assertEqual(config.scc.bilateral_solver_type, "LDL")

    def test_ignored_preconditioning_warning_points_to_caller(self):
        """Attribute the ignored preconditioning setting to the code that constructs the solver."""
        stage = self._stage("""
    uniform token newton:kamino:dynamicsSolver = "scc"
    uniform bool newton:kamino:constraints:usePreconditioning = true
""")
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.add_usd(stage)
        builder.add_shape_sphere(builder.add_body(mass=1.0), radius=0.1)
        model = builder.finalize(device="cpu")
        with self.assertWarnsRegex(newton.NewtonWarning, "usePreconditioning") as warning:
            SolverKamino(model)
        self.assertEqual(warning.filename, __file__)

        # A config instance is adjusted for SCC as well, unless it already disables preconditioning.
        with self.assertWarnsRegex(newton.NewtonWarning, "usePreconditioning"):
            config = SolverKamino.Config.from_model(model, dynamics=ConstrainedDynamicsConfig())
        self.assertFalse(config.dynamics.preconditioning)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            SolverKamino.Config.from_model(model, dynamics=ConstrainedDynamicsConfig(preconditioning=False))
