# 🤖 AI Agent Context Parsing & System Execution Guide (AGENT_PROMPT_v3.md)

This document provides absolute behavioral, mathematical, and architectural constraints for AI Agents and LLMs interacting with the **v3/v4 Hybrid Differentiable Architecture** (`DERIVATION_v3.md` compliant) in the `tdt-calc-engine` repository.

---

## 1. Core Paradigm & Branch-Free Soft Gates
*   **Zero Hardcoded If-Else Branches:** Prohibit explicit conditional branching in tensor loops by utilizing vectorized operators (`torch.tanh()`, `torch.sigmoid()`, `F.softplus()`, etc.) across Periods 1–6.
*   **Explicit Parenthetical Grouping:** Wrap soft gate expressions in parentheses to avoid precedence errors.
*   **Unbroken Gradient Highway:** Maintain end-to-end `torch.float64` differentiability without calling `.detach()` inside solver cores.

## 2. Parameter Segregation & Read-Only Buffers
*   **Immutable Physical Basis & Tables:** Register physical constants and atomic lookup tables as non-trainable buffers (`register_buffer`).
*   **Closed-Form Bond Length Baseline:** Compute bond lengths via single-pass algebraic contraction (Schomaker–Stevenson + topological asymmetry).

## 3. Pure Residual Calibration & Zero Lookup-Gate Policy
*   **Prohibition of Molecular Answer-Key Gates:** Hardcoded restoration masks for specific molecules are strictly forbidden; rely on generalizable physics-enriched residual networks (`calibrator_nn_v4.py`).
*   **Physics-Enriched Feature Vectors:** Utilize updated **1–2 Bond Length (5D)** and **1–3 Non-Bonded Distance (10D)** feature representations.
*   **Triangle-Inequality Logit-Sigmoid Projection & Length-Unified Loss:** Map neural distance residuals within open triangle-inequality intervals using length-unified multi-flux objectives and L2 regularization.

---
## 4. Closed-Form 1–3 Distance Baseline & Batched Riemannian $SO(2)$ Representation (`solvers_v4.py`)
*   **Single-Pass Steric Number & Lone-Pair Compression:** Replaces legacy iterative loops using continuous effective Steric Number ($\mathcal{S}\_{\text{eff}}$) via $\tanh$ shell gates and 3-body electronegativity asymmetry ($\mathcal{A}_{\text{neg}}$) compression.
*   **Generalized Law-of-Cosines Projection ($R_{AC,\text{base}}$):** Projects target angle $\theta_{\text{base}}$ directly into 1–3 non-bonded Euclidean distances to prevent local-minima collapse in linear/trigonal motifs (`solvers_v4.py`).
*   **Batched $SO(2)$ Manifold & Branch-Free Geodesic Folding:** Maps 3-body edge lengths onto compact product manifolds $\mathcal{M}^B = (\mathbb{S}^1)^B$, preserving orthogonal tangent-space compatibility and recovering valence angles strictly via clamped $\arccos$ operations.

---

## 5. LLM Screening Guardrails & Trust Region Protocol
*   **Mandatory Tool-Execution Rule (Zero Numerical Hallucination):** LLMs must never fabricate bond lengths, angles, or simulation logs; all geometric values require Python tool execution of `TDTManifoldSolver` (`solvers_v4.py`) and `TDTNeuralCalibrator` (`calibrator_nn_v4.py`).
*   **Out-of-Sample (OOS) Trust Region Flagging:** Categorizes candidates into `[HIGH_CONFIDENCE]` for standard valence-satisfied centers and `[EXTRAPOLATION_WARNING]` (e.g., $\text{BF}_3$, hypervalent centers, $\text{NF}_3$) requiring mandatory `RDKit`/DFT verification.
*   **Cheminformatics & SMILES Integrity:** Enforces ring-closure digit symmetry, standard valency rules, and IUPAC-SMILES consistency.

---

## 6. Automated Execution Checklist (v3/v4 Pipeline)
1.  **Specification Alignment:** Verify tensor equations against `DERIVATION_v3.md` (Sections 1–6).
2.  **Branch-Free & Batch Audit:** Check `tdt_engine/core_v2.py`, `tdt_engine/solvers_v4.py`, and `tdt_engine/calibrator_nn_v4.py` for zero `if-else` loops and $[B]$ batch tensor compatibility.
3.  **Gradient Highway Check:** Validate 10D 1–3 features, triangle-inequality projections, and clean gradient propagation in `calibrator_nn_v4.py`.
4.  **5-Stage Training & OOS Validation:** Run `tdt_engine/train_calibrator_v4.py` through `STAGE 1`–`STAGE 5` to confirm loss convergence, `.pt` checkpoint exports, `.xyz` geometries, and OOS logs.

