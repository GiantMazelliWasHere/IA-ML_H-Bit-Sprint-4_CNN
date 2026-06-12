# H-Bit

## IA-ML Sprint 4 — CNN para Reconhecimento Facial (Care Plus)

Projeto da Sprint 4 da disciplina de **Inteligência Artificial e Machine Learning**
(FIAP — Engenharia de Software) para o parceiro **Care Plus** (saúde e planos médicos).

> **Alinhamento técnico:** apesar de o título da sprint mencionar MLP, o
> requisito explícito do professor exige o uso de uma **Rede Neural Convolucional
> (CNN)** aplicada a imagens. Toda a solução foi construída com CNN em PyTorch.

Repositório: <https://github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN>

📄 **Relatório completo:** [docs/RELATORIO.md](docs/RELATORIO.md) ·
[docs/RELATORIO.pdf](docs/RELATORIO.pdf)

---

## 👥 Integrantes — Grupo H-Bit

> Engenharia de Software — FIAP

| Nome |
|---|
| **Edson Leonardo Pacheco Navia** |
| **Eduardo Mazelli** |
| **Lucas Masaki Nagahama** |
| **Joseh Gabriel Trimboli Agra** |
| **Pedro Henrique de Assumção Lima** |

---

## 1. Contexto / Problema

A Care Plus opera telemedicina, auto-atendimento em quiosques e atendimento
domiciliar. A **identificação do beneficiário** depende de CPF + carteirinha
digitados manualmente, o que gera fraudes, atrito (especialmente em idosos) e
tempo perdido em validação. A **análise da expressão emocional** durante
teleconsulta também apoia o profissional na avaliação do bem-estar mental do
paciente.

## 2. O que a IA faz — duas frentes

| # | Tarefa | Modelo | Dataset |
|---|---|---|---|
| 1 | **Identificar** o beneficiário entre N identidades | `FaceCNN` (do zero) | Olivetti Faces |
| 2 | **Classificar a emoção** facial (5 classes) | `ResNet18` (transfer learning ImageNet) | HACER |

Ambas são CNNs (atendem ao requisito do professor) e rodam em CPU em &lt;90s.

## 3. Datasets

| Frente | Dataset | Origem | Imgs | Classes |
|---|---|---|---:|---:|
| 1 | **Olivetti Faces** | `sklearn.datasets.fetch_olivetti_faces` (ORL 1992-94) | 400 | 40 |
| 2 | **HACER — Human Action and Emotion Recognition** | Kaggle `siwarammar/hacer-human-action-and-emotion-recognition` | 479 | 5 |

A escolha do **HACER** (opção 5 das 7 oferecidas) é o coração do projeto:
ele une **reconhecimento facial + emoção**, ligando diretamente ao princípio
de **saúde e bem-estar** do Care Plus. O Olivetti serve como validação
controlada da arquitetura (mais classes, dados mais limpos).

## 4. Ferramentas e arquitetura

- **Python 3.14** · **PyTorch 2.12 (CPU)** · **torchvision** (ResNet18 pré-treinada)
- **scikit-learn** (Olivetti + métricas) · **matplotlib + seaborn** (gráficos)
- **kaggle API** (download do HACER) · **reportlab** (PDF)

### FaceCNN (Frente 1)

```
Conv(1→32) → BN → ReLU → MaxPool        ─┐
Conv(32→64) → BN → ReLU → MaxPool         │  features
Conv(64→128) → BN → ReLU → MaxPool        │
Conv(128→256) → BN → ReLU → AdaptivePool ─┘  (256 features)
        ↓
Dropout(0.3) → Linear(256 → 40)              cabeça
```
399 mil parâmetros.

### FaceResNet18 (Frente 2)

```
ResNet18 (pesos ImageNet, backbone fine-tunado)
        ↓
Dropout(0.3) → Linear(512 → 5)               cabeça substituída
```
11,2 milhões de parâmetros.

## 5. Resultados (execução real)

| Métrica | Olivetti (FaceCNN) | HACER (ResNet18) |
|---|---|---|
| Tarefa | Identidade (40 classes) | Emoção (5 classes) |
| Chance aleatória | 2,5% | 20,0% |
| **Acurácia de teste** | **95,00%** | **52,86%** |
| Melhor val. acc. | 97,50% | 41,10% |
| F1-score macro | 0,9333 | 0,4298 |
| Tempo de treino | 50s | 77s |
| Épocas | 60 | 25 |

Artefatos por experimento em `outputs/<exp>/`: `metrics.json`, `history.csv`,
`training_curves.png`, `confusion_matrix.png`, `classification_report.txt`,
`model.pt`. A análise detalhada está no [relatório](docs/RELATORIO.md).

## 6. Como executar

```bash
pip install -r src/requirements.txt

# Frente 1: Olivetti (sem precisar do Kaggle)
python -m src.train --mode demo --model facecnn --epochs 60 \
    --batch-size 32 --lr 3e-3 --output-dir outputs/olivetti

# Frente 2: HACER (precisa de assets/kaggle.json - ver 6.1)
python -m src.download_hacer
python -m src.prepare_hacer
python -m src.train --mode hacer --data data/hacer_emotion --model resnet18 \
    --epochs 25 --batch-size 32 --lr 3e-4 --output-dir outputs/hacer

# Regenerar o PDF do relatório (lê outputs/olivetti e outputs/hacer)
python -m src.make_pdf
```

### 6.1. Configurando `assets/kaggle.json` para baixar o HACER

Para usar o HACER (ou qualquer outro dataset do Kaggle):

1. Acesse <https://www.kaggle.com/settings> → **API** → **Create New API Token**.
2. O navegador baixa um arquivo `kaggle.json` com a sua chave privada.
3. **Não commite esse arquivo!** O `.gitignore` já bloqueia `assets/kaggle.json`
   (somente `assets/kaggle.json.template` vai para o repositório).

O template em [`assets/kaggle.json.template`](assets/kaggle.json.template) tem a
estrutura esperada:

```json
{
  "username": "SEU_USUARIO_KAGGLE",
  "key": "SUA_API_KEY_KAGGLE_DE_40_CARACTERES"
}
```

**Forma rápida — preencher o template em `assets/`:**

```bash
# Linux/macOS
cp assets/kaggle.json.template assets/kaggle.json
# Windows (PowerShell)
Copy-Item assets/kaggle.json.template assets/kaggle.json

# Edite assets/kaggle.json e troque os placeholders pelos seus valores reais.
pip install kaggle
python -m src.download_hacer     # baixa e descompacta em data/raw/hacer
python -m src.prepare_hacer      # organiza por emoção em data/hacer_emotion
```

O script `download_hacer.py` procura `kaggle.json` em ordem:
1. `--creds <path>` (flag)
2. `$KAGGLE_CONFIG_DIR/kaggle.json` (variável de ambiente)
3. `./assets/kaggle.json` ← **recomendado**
4. `./kaggle.json` (retrocompat)
5. `~/.kaggle/kaggle.json` (padrão oficial)

> **Nunca compartilhe sua `kaggle.json`** — é equivalente a uma senha de acesso
> à sua conta Kaggle. Se vazar, revogue em
> <https://www.kaggle.com/settings> → *Expire API Token*.

## 7. Estrutura do repositório

```
.
├── README.md
├── .gitignore
├── assets/                           # credenciais e configs externas
│   ├── kaggle.json.template          # modelo (commitado)
│   └── kaggle.json                   # SEU arquivo (NUNCA commitar - .gitignore)
├── docs/                             # relatórios da Sprint
│   ├── RELATORIO.md
│   └── RELATORIO.pdf
├── src/
│   ├── __init__.py
│   ├── requirements.txt              # dependências do projeto
│   ├── model.py                      # FaceCNN + FaceResNet18 (build_model)
│   ├── data.py                       # Dataloaders Olivetti / HACER
│   ├── train.py                      # Treino, métricas, plots
│   ├── download_hacer.py             # Baixa HACER do Kaggle
│   ├── prepare_hacer.py              # Organiza HACER por emoção
│   └── make_pdf.py                   # Gera docs/RELATORIO.pdf
├── data/                             # gitignored
│   ├── raw/hacer/                    # download bruto do Kaggle
│   └── hacer_emotion/                # ImageFolder por emoção
└── outputs/                          # artefatos por experimento
    ├── olivetti/
    │   ├── metrics.json
    │   ├── history.csv
    │   ├── training_curves.png
    │   ├── confusion_matrix.png
    │   ├── classification_report.txt
    │   └── model.pt
    └── hacer/
        ├── metrics.json
        ├── ...
        └── model.pt
```

## 8. Limitações e próximos passos

- **HACER é pequeno** (479 imagens, 5 classes desbalanceadas — `disgust`=18).
  Em produção, coletar 1–2 mil imagens por emoção da base própria do Care Plus.
- **Sem detecção de rosto** — assumimos a imagem já contém um rosto centralizado.
  Próximo passo: integrar MTCNN ou Haar Cascade para pré-recortar o rosto.
- **Sem inferência em webcam** — o modelo treinado (`outputs/<exp>/model.pt`)
  é compatível com inferência ao vivo via OpenCV; falta o script `infer_webcam.py`.
- **LGPD** — biometria facial é dado sensível: produção exige consentimento
  explícito, criptografia em repouso/trânsito, direito ao esquecimento.

---

Repositório: <https://github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN>
