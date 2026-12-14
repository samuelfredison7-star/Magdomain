import io
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import magdomain as md

st.set_page_config(page_title="MagDomain — Simulação & Validação", layout="wide")

st.title("MagDomain — Propagação & Atenuação Magnética 3D")
st.caption("Software em Domínio Público (Unlicense / CC0) | Simulação 3D por Dipolos Acoplados + Validação Experimental")

mats = md.load_materials()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Simulador 3D",
    "2. Validação Experimental (CSV)",
    "3. Comparar Simulação vs. Real",
    "4. Catálogo de Materiais"
])

# ==============================================================================
# ABA 1: SIMULADOR 3D
# ==============================================================================
with tab1:
    col_cfg, col_res = st.columns([1, 2.2])

    with col_cfg:
        st.subheader("Geometria do Corpo")
        shape_type = st.selectbox("Forma", ["cylinder", "box", "sphere", "ellipsoid"],
                                  format_func=lambda x: {"cylinder": "Cilindro / Cano", "box": "Caixa / Placa",
                                                         "sphere": "Esfera / Casca", "ellipsoid": "Elipsoide"}[x])
        mat_name = st.selectbox("Material", list(mats.keys()))

        c1, c2, c3 = st.columns(3)
        cx = c1.number_input("Centro X (cm)", value=20.0)
        cy = c2.number_input("Centro Y (cm)", value=0.0)
        cz = c3.number_input("Centro Z (cm)", value=0.0)

        if shape_type == "cylinder":
            r_ext = st.number_input("Raio externo (cm)", value=1.5, min_value=0.1)
            r_int = st.number_input("Raio interno (cm) [0 = maciço]", value=1.0, min_value=0.0)
            comp = st.number_input("Comprimento (cm)", value=40.0, min_value=0.5)
            eixo = st.selectbox("Eixo", ["x", "y", "z"])
            shape_dict = {"type": "cylinder", "center": [cx, cy, cz], "radius": r_ext,
                          "inner_radius": r_int, "length": comp, "axis": eixo}
        elif shape_type == "box":
            sx = st.number_input("Tamanho X (cm)", value=40.0, min_value=0.2)
            sy = st.number_input("Tamanho Y (cm)", value=10.0, min_value=0.2)
            sz = st.number_input("Tamanho Z (cm)", value=1.0, min_value=0.1)
            shape_dict = {"type": "box", "center": [cx, cy, cz], "size": [sx, sy, sz]}
        elif shape_type == "sphere":
            r_ext = st.number_input("Raio externo (cm)", value=5.0, min_value=0.2)
            r_int = st.number_input("Raio interno (cm) [0 = maciço]", value=0.0, min_value=0.0)
            shape_dict = {"type": "sphere", "center": [cx, cy, cz], "radius": r_ext, "inner_radius": r_int}
        else:
            ax_x = st.number_input("Semi-eixo X (cm)", value=10.0, min_value=0.2)
            ax_y = st.number_input("Semi-eixo Y (cm)", value=4.0, min_value=0.2)
            ax_z = st.number_input("Semi-eixo Z (cm)", value=4.0, min_value=0.2)
            shape_dict = {"type": "ellipsoid", "center": [cx, cy, cz], "semi_axes": [ax_x, ax_y, ax_z]}

        st.subheader("Ímã (Fonte)")
        m_amp = st.number_input("Momento magnético m (A·m²)", value=8.0, min_value=0.01)
        m_dir = st.selectbox("Orientação do dipolo", ["+X", "-X", "+Y", "+Z"])
        dir_vec = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "+Z": [0, 0, 1]}[m_dir]
        m1, m2 = st.columns(2)
        x_start = m1.number_input("X inicial (cm)", value=-30.0)
        x_end = m2.number_input("X final (cm)", value=-1.0)
        t_start = m1.number_input("Início mov. (s)", value=0.3, min_value=0.0)
        t_move = m2.number_input("Duração mov. (s)", value=1.2, min_value=0.05)

        st.subheader("Sensores Hall")
        default_sensors = pd.DataFrame([
            {"Nome": "S1", "X (cm)": 5.0, "Y (cm)": 0.0, "Z (cm)": 0.0, "Eixo": "x"},
            {"Nome": "S2", "X (cm)": 15.0, "Y (cm)": 0.0, "Z (cm)": 0.0, "Eixo": "x"},
            {"Nome": "S3", "X (cm)": 25.0, "Y (cm)": 0.0, "Z (cm)": 0.0, "Eixo": "x"},
            {"Nome": "S4", "X (cm)": 35.0, "Y (cm)": 0.0, "Z (cm)": 0.0, "Eixo": "x"},
        ])
        sens_df = st.data_editor(default_sensors, num_rows="dynamic", use_container_width=True)

        with st.expander("Malha e Ruído do Sensor"):
            max_cells = st.slider("Máximo de células 3D", 200, 3000, 1000, step=100)
            dur = st.number_input("Duração total (s)", value=3.0, min_value=0.5)
            fs = st.number_input("Taxa amostragem (Hz)", value=500, min_value=50)
            white_rms = st.number_input("Ruído branco RMS (mT)", value=0.03, min_value=0.0, format="%.3f")

        run_sim = st.button("▶ Rodar Simulação 3D", type="primary", use_container_width=True)

    with col_res:
        @st.cache_resource(show_spinner=False)
        def _executar_simulacao_cache(cfg_json):
            cfg_local = json.loads(cfg_json)
            logs_local = []
            res_local = md.simulate(cfg_local, log=logs_local.append)
            ana_local = md.analyze(res_local["t"], res_local["meas"], res_local["dist_cm"], res_local["names"], n_boot=80)
            return res_local, ana_local, logs_local
            res_local.pop("bodies", None)
       
        if run_sim:
            cfg = md.default_cfg()
            cfg["bodies"] = [{"name": "corpo_1", "shape": shape_dict, "material": mat_name}]
            cfg["magnet"] = {"moment_Am2": m_amp, "direction": dir_vec,
                             "start_cm": [x_start, 0.0, 0.0], "end_cm": [x_end, 0.0, 0.0],
                             "t_start": t_start, "t_move": t_move}
            sensors_list = []
            for _, row in sens_df.iterrows():
                if pd.isna(row["Nome"]) or pd.isna(row["X (cm)"]):
                    continue
                ax_map = {"x": list((1, 0, 0)), "y": list((0, 1, 0)), "z": list((0, 0, 1))}
                sensors_list.append({
                    "name": str(row["Nome"]),
                    "pos_cm": [float(row["X (cm)"]), float(row["Y (cm)"]), float(row["Z (cm)"])],
                    "axis": ax_map.get(str(row["Eixo"]).lower(), list((1, 0, 0)))
                })
            cfg["sensors"] = sensors_list
            cfg["sim"].update({"duration": dur, "fs": int(fs), "max_cells": int(max_cells), "n_positions": 12})
            cfg["noise"]["white_rms_mT"] = white_rms

            with st.spinner("Calculando acoplamento dipolar 3D..."):
                res, ana, logs = _executar_simulacao_cache(json.dumps(cfg, sort_keys=True))
                st.session_state["last_sim"] = (res, ana)

            fig = md.dashboard(ana, None, res, show=False, title="MagDomain — Simulação 3D")
            st.pyplot(fig)
            plt.close(fig)

            # Botões de download
            csv_buf = io.StringIO()
            np.savetxt(csv_buf, np.vstack([res["t"], res["meas"]]).T, delimiter=",",
                       header="t_s," + ",".join(f"{n}_mT" for n in res["names"]), comments="")
            c_dl1, c_dl2 = st.columns(2)
            c_dl1.download_button("⬇ Baixar Sinais Simulados (.csv)", csv_buf.getvalue(), "sinais_simulados.csv", "text/csv")
            c_dl2.download_button("⬇ Baixar Configuração (.json)", json.dumps(cfg, indent=2), "cena_magdomain.json", "application/json")

            with st.expander("Relatório Técnico Completo"):
                st.text(md.report_text(ana, logs))
        elif "last_sim" in st.session_state:
            res, ana = st.session_state["last_sim"]
            fig = md.dashboard(ana, None, res, show=False, title="MagDomain — Simulação 3D")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Configure os parâmetros à esquerda e clique em **Rodar Simulação 3D**.")


# ==============================================================================
# ABA 2: VALIDAÇÃO EXPERIMENTAL (CSV)
# ==============================================================================
with tab2:
    st.subheader("Importar Dados Medidos na Bancada")
    st.markdown("O arquivo `.csv` deve ter a **1ª coluna como tempo (s)** e as colunas seguintes como os **sensores**.")

    up = st.file_uploader("Arraste seu arquivo CSV aqui", type=["csv", "txt"])
    c_u1, c_u2, c_u3 = st.columns(3)
    unit = c_u1.selectbox("Unidade das leituras", ["mT", "uT", "T", "G"])
    dist_str = c_u2.text_input("Distâncias dos sensores (cm, separadas por vírgula)", "5, 15, 25, 35")
    rel_sys = c_u3.number_input("Incerteza sistemática (%)", value=2.0, min_value=0.0) / 100.0

    if up is not None:
        try:
            t_exp, Y_exp, names_exp, resampled = md.load_experimental_csv(up, unit)
            if resampled:
                st.warning("Passo de tempo irregular detectado (jitter). Os sinais foram reamostrados automaticamente para grade uniforme.")
            dists = [float(x.strip()) for x in dist_str.split(",") if x.strip()]
            if len(dists) != len(Y_exp):
                st.error(f"Você informou {len(dists)} distâncias, mas o CSV possui {len(Y_exp)} colunas de sensores ({', '.join(names_exp)}).")
            else:
                ana_exp = md.analyze(t_exp, Y_exp, dists, names_exp, rel_sys=rel_sys)
                st.session_state["last_exp"] = ana_exp
                fig_exp = md.dashboard(ana_exp, None, None, show=False, title="MagDomain — Análise Experimental")
                st.pyplot(fig_exp)
                plt.close(fig_exp)
                with st.expander("Relatório Estatístico Experimental"):
                    st.text(md.report_text(ana_exp))
        except Exception as e:
            st.error(f"Erro ao processar CSV: {e}")

# ==============================================================================
# ABA 3: COMPARAÇÃO DIRETA (SIMULAÇÃO VS REAL)
# ==============================================================================
with tab3:
    st.subheader("Validação Cruzada: Modelo Teórico vs. Bancada")
    if "last_sim" not in st.session_state or "last_exp" not in st.session_state:
        st.info("Rode uma **Simulação 3D** (Aba 1) e carregue um **CSV Experimental** (Aba 2) para sobrepor os resultados aqui.")
    else:
        _, ana_s = st.session_state["last_sim"]
        ana_e = st.session_state["last_exp"]

        fig_cmp, ax_c = plt.subplots(figsize=(10, 4.5))
        if "x" in ana_s:
            ax_c.errorbar(ana_s["x"], ana_s["y"], yerr=ana_s["s"], fmt="s--", color="#16324f", label="Simulação 3D (±1σ)")
        if "x" in ana_e:
            ax_c.errorbar(ana_e["x"], ana_e["y"], yerr=ana_e["s"], fmt="o-", color="#c0392b", label="Experimento Real (±1σ)")
        ax_c.set_xlabel("Distância à fonte (cm)")
        ax_c.set_ylabel("|ΔB| (mT)")
        ax_c.set_title("Sobreposição: Atenuação Simulada vs. Medida")
        ax_c.grid(True, alpha=0.3)
        ax_c.legend()
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)
        # Tabela comparativa
        rows_cmp = []
        for ds, ys, ns in zip(ana_s["dists"], [m["dB"] for m in ana_s["metrics"]], ana_s["names"]):
            idx_near = int(np.argmin(np.abs(ana_e["dists"] - ds)))
            de = ana_e["dists"][idx_near]
            ye = ana_e["metrics"][idx_near]["dB"]
            err_rel = 100 * (abs(ys) - abs(ye)) / (abs(ye) + 1e-12)
            rows_cmp.append({
                "Sensor Sim.": ns,
                "Dist. Sim (cm)": ds,
                "|ΔB| Simulado (mT)": round(abs(ys), 3),
                "Dist. Exp (cm)": de,
                "|ΔB| Real (mT)": round(abs(ye), 3),
                "Desvio Relativo (%)": f"{err_rel:+.1f}%"
            })
        st.dataframe(pd.DataFrame(rows_cmp), use_container_width=True) 
# ==============================================================================
# ABA 4: CATÁLOGO DE MATERIAIS
# ==============================================================================
with tab4:
    st.subheader("Materiais Salvos (materiais.json)")
    st.dataframe(pd.DataFrame.from_dict(mats, orient="index"), use_container_width=True)

    st.markdown("### Adicionar ou Atualizar Material")
    with st.form("add_mat"):
        m_id = st.text_input("Nome identificador (sem espaços, ex: aco_inox_304)")
        c_m1, c_m2, c_m3, c_m4 = st.columns(4)
        chi0 = c_m1.number_input("Susceptibilidade χ₀", value=150.0, min_value=0.1)
        ms = c_m2.number_input("Saturação Ms (A/m)", value=1.5e6, format="%.2e")
        sig = c_m3.number_input("Condutividade σ (S/m)", value=4.0e6, format="%.2e")
        tau_ms = c_m4.number_input("Relaxação τ (ms) [0 = auto]", value=0.0, min_value=0.0)
        if st.form_submit_button("Salvar Material"):
            if m_id.strip():
                md.save_material(m_id.strip(), chi0, ms, sig, tau_ms / 1000.0 if tau_ms > 0 else None)
                st.success(f"Material '{m_id}' salvo em materiais.json! Recarregue a página para usar.")
            else:
                st.warning("Informe um nome válido para o material.")
