# MagDomain — Simulação 3D e Validação Experimental Magnética

Software em **Domínio Público (The Unlicense / CC0)** para simulação 3D de propagação e atenuação de campos magnéticos em corpos ferromagnéticos e análise estatística de dados experimentais de sensores Hall.

## Como Instalar
```bash
pip install -r requirements.txt
```

## Como Usar

### 1. Interface Gráfica Interativa (Navegador)
```bash
streamlit run app.py
```

### 2. Linha de Comando (CLI)
- **Autoteste analítico:** `python magdomain.py selftest`
- **Simulação padrão:** `python magdomain.py demo --out saida`
- **Analisar CSV experimental:** `python magdomain.py analyze dados.csv --dist 5,15,25,35 --unit mT --out resultado`
