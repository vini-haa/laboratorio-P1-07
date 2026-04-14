# Laboratório 07 — Especialização de LLMs com LoRA e QLoRA

Pipeline completo de fine-tuning do modelo **Llama 2 7B** utilizando técnicas de
eficiência de parâmetros (**PEFT/LoRA**) e quantização (**QLoRA 4-bit**) para
viabilizar o treinamento em hardware limitado.

**Domínio do dataset:** Programação Python (pares instrução/resposta gerados via
API da OpenAI).

## Estrutura do Projeto

```
laboratorio-P1-07/
├── scripts/
│   ├── generate_dataset.py   # Gera o dataset sintético via OpenAI
│   ├── train.py              # Pipeline de fine-tuning com QLoRA + LoRA
│   └── inference.py          # Testa o modelo treinado
├── data/                     # Datasets gerados (train.jsonl, test.jsonl)
├── requirements.txt
└── README.md
```

## Pré-requisitos

- Python 3.10+
- GPU com ao menos 16GB de VRAM (recomendado)
- Conta na OpenAI com API key
- Acesso ao modelo Llama 2 na HuggingFace

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

### 1. Gerar o dataset sintético

```bash
export OPENAI_API_KEY="sua-chave-aqui"
python scripts/generate_dataset.py --num-samples 55
```

Isso cria `data/train.jsonl` (90%) e `data/test.jsonl` (10%).

### 2. Treinar o modelo

```bash
python scripts/train.py
```

O adaptador LoRA treinado será salvo em `output_model/`.

### 3. Testar o modelo treinado

```bash
python scripts/inference.py --prompt "How do list comprehensions work in Python?"
```

## Configurações Exigidas pelo Laboratório

### Quantização (QLoRA)
- `load_in_4bit=True`
- `bnb_4bit_quant_type="nf4"` (NormalFloat 4-bit)
- `bnb_4bit_compute_dtype=torch.float16`

### LoRA
- **Rank (r):** 64
- **Alpha:** 16
- **Dropout:** 0.1
- **Task type:** CAUSAL_LM

### Treinamento
- **Otimizador:** `paged_adamw_32bit`
- **LR Scheduler:** `cosine`
- **Warmup ratio:** 0.03

---

## Nota sobre Uso de IA

Partes geradas/complementadas com IA, revisadas por **Vinicius Henrique**.
