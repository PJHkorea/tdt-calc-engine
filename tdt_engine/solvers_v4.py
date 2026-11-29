import torch
import torch.nn.functional as F
from tdt_engine.core_v2 import TDTEngineCore

class TDTManifoldSolver:
    def __init__(self, core_engine: TDTEngineCore = None, device: str = None):
        self.core = core_engine if core_engine else TDTEngineCore()
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.a0 = torch.tensor(self.core.a0, dtype=torch.float64, device=self.device)
        self.omega_1 = torch.tensor(self.core.omega_1, dtype=torch.float64, device=self.device)
        self.alpha = torch.tensor(self.core.alpha, dtype=torch.float64, device=self.device)
        
        # core.py에 내장된 T_cov, T_chi 배열을 그대로 가져와 PyTorch 텐서화 (중복 제거)
        self.T_cov = torch.tensor(self.core.T_cov, dtype=torch.float64, device=self.device)
        self.T_chi = torch.tensor(self.core.T_chi, dtype=torch.float64, device=self.device)

    def _to_tensor(self, val):
        if isinstance(val, torch.Tensor):
            return val.to(dtype=torch.float64, device=self.device)
        return torch.tensor(val, dtype=torch.float64, device=self.device)

    def lookup_atomic_constants(self, nu):
        nu_t = self._to_tensor(nu)
        idx = torch.clamp(torch.floor(nu_t).to(torch.long), min=1, max=86)
        return self.T_cov[idx], self.T_chi[idx]

    def compute_topological_density_tensor(self, nu_core) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nu_t = self._to_tensor(nu_core)
        _, N_shell = self.compute_automated_shell_tensor(nu_t)  # torch.round 대신 연속값(n_shell_continuous) 사용
        r_cov, _ = self.lookup_atomic_constants(nu_t)
        
        zeta_density = 1e-5 + torch.log(1.0 + (self.omega_1 * F.softplus(nu_t - 1.0)) / (2.0 * torch.pi))
        theta_shell = (0.5 + 0.5 * torch.tanh((N_shell - 1.5) / 0.1))
        core_val = (self.omega_1 * nu_t) / (self.alpha * (N_shell ** 2) * (torch.pi ** 2))
        a_C = r_cov * (1.0 + self.alpha * zeta_density * theta_shell) * torch.tanh(core_val)
        
        kepler_packing = torch.pi / torch.sqrt(torch.tensor(18.0, dtype=torch.float64, device=self.device))
        rho_C = torch.tanh(((a_C / self.a0) ** 2) * kepler_packing) * (1.0 + self.alpha * zeta_density)
        return rho_C, a_C, zeta_density


    def _get_core_tensors(self, nu_core) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.compute_topological_density_tensor(nu_core)

    def compute_automated_shell_tensor(self, nu_core) -> tuple[torch.Tensor, torch.Tensor]:
        nu_t = self._to_tensor(nu_core)
        delta = self.alpha * self.omega_1
        critical_nodes = torch.tensor([2.0, 10.0, 18.0, 36.0, 54.0], dtype=torch.float64, device=self.device)
        phase_transitions = (0.5 + 0.5 * torch.tanh((nu_t.unsqueeze(-1) - (critical_nodes + 0.5)) / delta))
        n_shell_continuous = 1.0 + torch.sum(phase_transitions, dim=-1)
        return n_shell_continuous, n_shell_continuous


    def _compute_bond_length_tensor(self, nu_A, nu_B, nu_bond=1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nu_A_t, nu_B_t, nu_bond_t = self._to_tensor(nu_A), self._to_tensor(nu_B), self._to_tensor(nu_bond)
        eps = 1e-8

        rho_A, a_A, _ = self.compute_topological_density_tensor(nu_A_t)
        rho_B, a_B, _ = self.compute_topological_density_tensor(nu_B_t)
        _, chi_A = self.lookup_atomic_constants(nu_A_t)
        _, chi_B = self.lookup_atomic_constants(nu_B_t)

        asymmetry_factor = ((nu_A_t - nu_B_t) / (nu_A_t + nu_B_t + eps)) ** 2
        delta_rho = torch.sqrt((rho_A - rho_B) ** 2 + eps) / (rho_A + rho_B + eps)
        scale_invariant = torch.tanh(rho_A * rho_B)

        ionic_field_modifier = self.alpha * torch.sqrt(self.omega_1) * delta_rho * scale_invariant
        ionic_contraction = (1.0 - ionic_field_modifier) / (1.0 + self.alpha * asymmetry_factor)
        geometric_ionic_limit = 1.0 + (self.alpha * (self.omega_1 / torch.pi))
        universal_ionic_scale = 1.0 + (geometric_ionic_limit - 1.0) * torch.tanh(delta_rho / self.alpha)

        chi_tensor = (1.0 - self.alpha * asymmetry_factor * self.omega_1 * (torch.pi / 2.0)) * ionic_contraction * universal_ionic_scale

        bond_order_damp = 1.0 / (1.0 + self.alpha * self.omega_1 * (nu_bond_t - 1.0))
        triple_bond_gate = 1.0 - (self.alpha * self.omega_1 / torch.pi) * (0.5 + 0.5 * torch.tanh((nu_bond_t - 1.5) / 0.05))
        B_scale = bond_order_damp * triple_bond_gate

        nu_min, nu_max = torch.minimum(nu_A_t, nu_B_t), torch.maximum(nu_A_t, nu_B_t)
        H_gate = (0.5 + 0.5 * torch.tanh((1.5 - nu_min) / 0.05)) * (0.5 + 0.5 * torch.tanh((nu_max - 1.5) / 0.05))
        H_expansion = 1.0 + H_gate * self.alpha * asymmetry_factor * self.omega_1

        a_A_mod = a_A * B_scale * H_expansion * chi_tensor
        a_B_mod = a_B * B_scale * H_expansion * chi_tensor

        c_SS = 0.08
        R_bond = (a_A_mod + a_B_mod) - c_SS * torch.sqrt((chi_A - chi_B) ** 2 + eps) * (1.0 - H_gate)
        return R_bond, a_A_mod, a_B_mod

    def compute_bond_length(self, nu_A, nu_B, nu_bond=1.0):
        R_bond, a_A_mod, a_B_mod = self._compute_bond_length_tensor(nu_A, nu_B, nu_bond)
        if R_bond.ndim == 0:
            return float(R_bond.detach().item()), float(a_A_mod.detach().item()), float(a_B_mod.detach().item())
        return R_bond, a_A_mod, a_B_mod



    def _compute_13_distance_baseline_tensor(
        self, nu_center, nu_side1, nu_side2, nu_b1=1.0, nu_b2=1.0, n_lig=2.0, sigma_bond=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """
        [DERIVATION_v3 Section 4.1 & 4.2 - Closed-Form VSEPR 및 1-3 거리 기저(R_AC_base)]
        800-step 반복 최적화를 제거하고 단일 패스(Single-pass) 해석적 연산으로
        결합 길이(R_AB, R_BC)와 1-3 비결합 거리 기저(R_AC_base)를 산출합니다.
        """
        nu_c_t = self._to_tensor(nu_center)
        nu_s1_t = self._to_tensor(nu_side1)
        nu_s2_t = self._to_tensor(nu_side2)
        nb1_t = self._to_tensor(nu_b1)
        nb2_t = self._to_tensor(nu_b2)
        n_lig_t = self._to_tensor(n_lig)

        is_scalar = (nu_c_t.ndim == 0)
        if is_scalar:
            nu_c_t = nu_c_t.unsqueeze(0)
            nu_s1_t = nu_s1_t.unsqueeze(0)
            nu_s2_t = nu_s2_t.unsqueeze(0)
            nb1_t = nb1_t.unsqueeze(0)
            nb2_t = nb2_t.unsqueeze(0)
            n_lig_t = n_lig_t.unsqueeze(0)

        B = nu_c_t.shape[0]
        if sigma_bond is None:
            sigma_bond_t = nb1_t + nb2_t
        else:
            sigma_bond_t = self._to_tensor(sigma_bond)
            if sigma_bond_t.ndim == 0:
                sigma_bond_t = sigma_bond_t.expand(B)

        eps = 1e-8

        # 1. Section 3: Closed-form 1-2 결합 길이(R_AB, R_BC) 및 중심 위상 밀도(rho_C)
        R_AB, _, _ = self._compute_bond_length_tensor(nu_c_t, nu_s1_t, nb1_t)
        R_BC, _, _ = self._compute_bond_length_tensor(nu_c_t, nu_s2_t, nb2_t)
        rho_C, _, _ = self.compute_topological_density_tensor(nu_c_t)

        # 2. Section 4.1: 연속 가전자 및 비공유 전자쌍 밀도(rho_LP)
        _, N_shell_cont = self.compute_automated_shell_tensor(nu_c_t)
        theta_2 = (0.5 + 0.5 * torch.tanh((N_shell_cont - 1.5) / 0.1))
        theta_3 = (0.5 + 0.5 * torch.tanh((N_shell_cont - 2.5) / 0.1))
        valence_electrons = nu_c_t - 2.0 * theta_2 - 8.0 * theta_3

        raw_lone_pair = (valence_electrons - sigma_bond_t) / 2.0
        rho_LP = F.softplus(raw_lone_pair, beta=50.0)

        # 3. Section 4.1: 유효 입체수(S_eff) 기반 연속 VSEPR 기준각(theta_VSEPR)
        S_eff = n_lig_t + rho_LP
        tau_s = 0.12
        theta_lin = torch.pi
        theta_trig = 2.0 * torch.pi / 3.0
        theta_tet = torch.tensor(109.4712 * torch.pi / 180.0, dtype=torch.float64, device=self.device)

        w_lin = 0.5 * (1.0 - torch.tanh((S_eff - 2.5) / tau_s))
        w_tet = 0.5 * (1.0 + torch.tanh((S_eff - 3.5) / tau_s))
        w_trig = 1.0 - w_lin - w_tet
        theta_vsepr = w_lin * theta_lin + w_trig * theta_trig + w_tet * theta_tet

        # 4. Section 4.1: 비공유 전자쌍 각도 압축(kappa_LP) 및 3체 전기음성도 비대칭(A_neg)
        kappa_LP = torch.tensor(2.2 * torch.pi / 180.0, dtype=torch.float64, device=self.device)
        A_neg = torch.sqrt((nu_c_t - 0.5 * (nu_s1_t + nu_s2_t)) ** 2 + eps) / (nu_c_t + 0.5 * (nu_s1_t + nu_s2_t))
        theta_base = theta_vsepr - kappa_LP * rho_LP * (1.0 + self.alpha * self.omega_1 * A_neg)

        # 5. Section 4.2: 일반 제2코사인 법칙을 통한 1-3 비결합 거리 기저(R_AC_base) 투영
        R_AC_base = torch.sqrt((R_AB ** 2) + (R_BC ** 2) - 2.0 * R_AB * R_BC * torch.cos(theta_base) + eps)

        return R_AB, R_BC, R_AC_base, theta_base, rho_C, rho_LP, is_scalar

    def _compute_angle_tensor(self, nu_center, nu_side1, nu_side2, nu_b1=1.0, nu_b2=1.0, n_lig=2.0, sigma_bond=None):
        """
        [DERIVATION_v3 Section 5.2 - Batched Riemannian SO(2) 투영 및 무분기 각도 복원]
        1-3 거리 기저(R_AC_base)로부터 단위원(S^1) 다양체 좌표를 구성하고
        arccos 기반 무분기(Branch-free) 측지선 폴딩으로 라디안 각도를 반환합니다.
        """
        R_AB, R_BC, R_AC_base, _, _, _, is_scalar = self._compute_13_distance_baseline_tensor(
            nu_center, nu_side1, nu_side2, nu_b1, nu_b2, n_lig, sigma_bond
        )
        eps = 1e-8
        eps_sin = 1e-12
        eps_acos = 1e-7

        # Section 5.2: 단위원 S^1 다양체 투영 (x_1 = cos(theta), x_2 = sin(theta))
        x_1_raw = ((R_AB ** 2) + (R_BC ** 2) - (R_AC_base ** 2)) / (2.0 * R_AB * R_BC + eps)
        x_2_raw = torch.sqrt(torch.clamp(1.0 - (x_1_raw ** 2), min=0.0) + eps_sin)
        X = torch.stack([x_1_raw, x_2_raw], dim=-1)
        X = X / (torch.norm(X, dim=-1, keepdim=True) + eps_sin)

        # Branch-free Geodesic Folding: arccos(x_1)로 [0, pi] 물리 각도 즉시 복원
        final_theta_rad = torch.acos(torch.clamp(X[:, 0], min=-1.0 + eps_acos, max=1.0 - eps_acos))
        return final_theta_rad[0] if is_scalar else final_theta_rad

    def compute_angle(self, nu_center, nu_side1, nu_side2, nu_b1=1.0, nu_b2=1.0, n_lig=2.0, sigma_bond=None):
        """외부 호환용 Degree(°) 단위 스칼라/텐서 반환 인터페이스"""
        theta_rad = self._compute_angle_tensor(nu_center, nu_side1, nu_side2, nu_b1, nu_b2, n_lig, sigma_bond)
        deg = torch.rad2deg(theta_rad)
        if deg.ndim == 0:
            return float(deg.item())
        return deg



# =====================================================================
# 🧪 [정식 검증] TDTManifoldSolver v3 고속 하이브리드 연산 벤치마크 메인
# =====================================================================

if __name__ == "__main__":
    import time

    engine = TDTManifoldSolver()
    print("═" * 80)
    print(f" TDTUltimateEngineV3 (DERIVATION_v3 Verification | Backend: {engine.device.upper()}) ")
    print("═" * 80)
    
    print("\n [1] 결합 길이 (Bond Length) 측정 스펙트럼 (12 Cases - 4·5주기 할로겐 포함)")
    print("-" * 80)
    cases_length = [
        # 분자명, 원자A, 원자B, 결합차수(nu_bond), 실제관측값(Å)
        ("H2",   1,  1, 1.0, 0.7414), 
        ("HF",   1,  9, 1.0, 0.9168), 
        ("HCl",  1, 17, 1.0, 1.2746),
        ("HBr",  1, 35, 1.0, 1.4140),  # 4주기 브롬 검증 추가
        ("HI",   1, 53, 1.0, 1.6080),  # 5주기 요오드 검증 추가
        ("LiF",  3,  9, 1.0, 1.5639), 
        ("CO",   6,  8, 3.0, 1.1283),
        ("N2",   7,  7, 3.0, 1.0977),
        ("NaF", 11,  9, 1.0, 1.9260),
        ("F2",   9,  9, 1.0, 1.4119),
        ("BF",   5,  9, 1.3, 1.2626),
        ("LiH",  3,  1, 1.0, 1.5959)
    ]
    
    for name, z_A, z_B, nu_b, obs in cases_length:
        calc, _, _ = engine.compute_bond_length(z_A, z_B, nu_b)
        print(f" - {name:5s} | Calc: {calc:.4f} Å | Obs: {obs:.4f} Å | Error: {calc-obs:+.4f} Å")
        
    print("\n [2] 1-3 거리 기저(R_AC_base) 및 결합 각도 상전이 스펙트럼 (11 Cases - BF3 포함)")
    print("-" * 80)
    cases_angle = [
        # 분자명, 중심, 외각1, 외각2, 차수1, 차수2, 총리간드(n_lig), 총결합차수(sigma_bond), 관측값(°)
        ("CO2",  6,  8,  8, 2.0, 2.0, 2.0, 4.0, 180.00),
        ("CH4",  6,  1,  1, 1.0, 1.0, 4.0, 4.0, 109.47), 
        ("H2O",  8,  1,  1, 1.0, 1.0, 2.0, 2.0, 104.50),
        ("NH3",  7,  1,  1, 1.0, 1.0, 3.0, 3.0, 106.70), 
        ("H2S", 16,  1,  1, 1.0, 1.0, 2.0, 2.0,  92.11),
        ("PH3", 15,  1,  1, 1.0, 1.0, 3.0, 3.0,  93.50),
        ("NF3",  7,  9,  9, 1.0, 1.0, 3.0, 3.0, 102.30),
        ("OF2",  8,  9,  9, 1.0, 1.0, 2.0, 2.0, 103.30),
        ("SO2", 16,  8,  8, 1.5, 1.5, 2.0, 3.0, 119.30),
        ("ClO2",17,  8,  8, 1.5, 1.5, 2.0, 3.0, 111.00),
        ("BF3",  5,  9,  9, 1.3, 1.3, 3.0, 3.9, 120.00)   # 기존 v2에서 28°로 붕괴하던 BF3 검증 추가
    ]
    
    for name, z_C, z_S1, z_S2, nu_b1, nu_b2, n_lig, sig_b, obs in cases_angle:
        _, _, r_ac_base, _, _, _, _ = engine._compute_13_distance_baseline_tensor(
            z_C, z_S1, z_S2, nu_b1=nu_b1, nu_b2=nu_b2, n_lig=n_lig, sigma_bond=sig_b
        )
        calc = engine.compute_angle(z_C, z_S1, z_S2, nu_b1=nu_b1, nu_b2=nu_b2, n_lig=n_lig, sigma_bond=sig_b)
        print(f" - {name:5s} | R_AC_base: {r_ac_base.item():.4f} Å | Calc: {calc:6.2f}° | Obs: {obs:6.2f}° | Error: {calc-obs:+6.2f}°")

    print("\n [3] 배치 텐서([B=11]) 병렬 연산 속도 및 일관성 검증")
    print("-" * 80)
    b_c   = torch.tensor([c[1] for c in cases_angle], dtype=torch.float64)
    b_s1  = torch.tensor([c[2] for c in cases_angle], dtype=torch.float64)
    b_s2  = torch.tensor([c[3] for c in cases_angle], dtype=torch.float64)
    b_nb1 = torch.tensor([c[4] for c in cases_angle], dtype=torch.float64)
    b_nb2 = torch.tensor([c[5] for c in cases_angle], dtype=torch.float64)
    b_nl  = torch.tensor([c[6] for c in cases_angle], dtype=torch.float64)
    b_sb  = torch.tensor([c[7] for c in cases_angle], dtype=torch.float64)

    t0 = time.perf_counter()
    batch_angles = engine.compute_angle(b_c, b_s1, b_s2, nu_b1=b_nb1, nu_b2=b_nb2, n_lig=b_nl, sigma_bond=b_sb)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f" ▶ 11대 분자 동시 배치 연산 완료 시간 : {elapsed_ms:.2f} ms")
    print(f" ▶ 배치 출력 텐서 (Degree)          : \n   {torch.round(batch_angles, decimals=2)}")
    print("═" * 80)

