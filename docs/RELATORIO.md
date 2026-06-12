# Relatório — Sprint 4 (IA & ML)
## Reconhecimento Facial com CNN para a Care Plus

**Disciplina:** Inteligência Artificial e Machine Learning
**Curso:** Engenharia de Software — FIAP
**Sprint:** 4 — CNN para imagens/vídeo
**Cliente parceiro:** Care Plus (saúde e planos médicos)
**Repositório:** <https://github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN>

> **Alinhamento técnico:** o título da sprint menciona MLP, mas o requisito do
> professor exige **CNN aplicada a imagens/vídeo**. Toda a solução foi
> implementada como CNN em PyTorch.

---

## Integrantes — Grupo H-Bit

> Engenharia de Software — FIAP

| Nome |
|---|
| **Edson Leonardo Pacheco Navia** |
| **Eduardo Mazelli** |
| **Lucas Masaki Nagahama** |
| **Joseh Gabriel Trimboli Agra** |
| **Pedro Henrique de Assumção Lima** |

---

## 1. Problema

A Care Plus opera atendimentos remotos (telemedicina) e auto-atendimento em
quiosques. Hoje, a **identificação do beneficiário** depende do CPF + número de
carteirinha digitados manualmente. Isso gera:

1. **Fraudes** por uso indevido da carteirinha por terceiros.
2. **Atrito na jornada do paciente**, especialmente idosos com dificuldade em
   digitação, prejudicando a experiência de cuidado.
3. **Tempo desperdiçado** em validação manual pelo profissional de saúde.

Esses pontos têm impacto direto no princípio de **saúde e bem-estar**: quanto
maior o atrito de acesso, menor a adesão do paciente ao plano de cuidado.
A análise da **expressão emocional** durante a teleconsulta também apoia o
profissional na avaliação do **bem-estar mental** do paciente.

## 2. O que a IA faz

Foram entregues **duas frentes** que cobrem ambos os ângulos do problema:

| # | Tarefa | Saída |
|---|---|---|
| 1 | **Reconhecer (identificar) o beneficiário** entre N identidades cadastradas | Identidade prevista (0..N-1) |
| 2 | **Classificar a emoção facial** do paciente (angry/disgust/happy/neutral/sad) | Emoção prevista (5 classes) |

Ambas usam **CNNs**: a Frente 1 com uma arquitetura própria (`FaceCNN`),
a Frente 2 com **transfer learning** sobre `ResNet18` pré-treinada em ImageNet.

## 3. Dados

### Datasets

| # | Frente | Dataset | Origem | Imagens | Classes |
|---|---|---|---|---|---|
| 1 | Identidade | **Olivetti Faces** | sklearn (ORL Database 1992–94) | 400 | 40 indivíduos |
| 2 | Emoção | **HACER: Human Action and Emotion Recognition** | Kaggle (`siwarammar/hacer-human-action-and-emotion-recognition`) | 479 (rostos recortados) | 5 emoções |

### Origem das imagens

- **Olivetti:** rostos reais, 64×64 em escala de cinza, embarcado em
  `sklearn.datasets.fetch_olivetti_faces`. Validação ponta-a-ponta do pipeline.
- **HACER (dataset escolhido da lista de 7):** opção 5 da sprint — escolhida
  por unir reconhecimento facial e **emoção**, alinhada ao princípio de
  **saúde e bem-estar**. Baixado via API Kaggle (`src/download_hacer.py`)
  usando o `assets/kaggle.json`; reorganizado em formato `ImageFolder` por
  emoção (`src/prepare_hacer.py`).
- **Webcam:** inferência ao vivo é o próximo passo (modelo treinado já
  exportado em `outputs/<exp>/model.pt`).

### Distribuição do HACER (após organização por emoção)

| Emoção | Imagens |
|---|---:|
| neutral | 138 |
| happy | 137 |
| angry | 97 |
| sad | 89 |
| disgust | 18 |
| **Total** | **479** |

A classe `disgust` é severamente sub-representada; tratamos isso com **class
weights** inversamente proporcionais à frequência na `CrossEntropyLoss`.

### Pré-processamento
- Redimensionamento para **64×64**.
- Normalização: ImageNet stats no HACER (RGB), `mean=0.5/std=0.5` no Olivetti (grayscale).
- **Augmentation (treino):** flip horizontal, rotação afim ±10°, translação 5–6%,
  color jitter (HACER).
- **Split estratificado por classe:** 70% treino / 15% validação / 15% teste.

## 4. Modelo

### Ferramentas utilizadas
- **Python 3.14**
- **PyTorch 2.12 (CPU)** — framework principal.
- **torchvision** — `ResNet18` pré-treinada + transformações.
- **scikit-learn** — métricas e dataset Olivetti.
- **matplotlib + seaborn** — visualização.
- **kaggle API** — download do HACER usando `assets/kaggle.json`.
- **reportlab** — geração deste PDF.

### Estrutura básica da CNN

#### 4.1. FaceCNN (Frente 1 — Olivetti)
Arquitetura VGG-like com 4 blocos convolucionais + cabeça densa:

```
Entrada: (1, 64, 64) imagem em escala de cinza
│
├── Bloco 1: Conv(1→32, 3×3) + BN + ReLU + MaxPool(2)   → (32, 32, 32)
├── Bloco 2: Conv(32→64, 3×3) + BN + ReLU + MaxPool(2)  → (64, 16, 16)
├── Bloco 3: Conv(64→128, 3×3) + BN + ReLU + MaxPool(2) → (128, 8, 8)
├── Bloco 4: Conv(128→256, 3×3) + BN + ReLU + AdaptivePool(1) → (256, 1, 1)
│
└── Cabeça: Flatten → Dropout(0.3) → Linear(256 → 40)
```
**Parâmetros treináveis:** 399.080.

#### 4.2. FaceResNet18 (Frente 2 — HACER, transfer learning)

```
Entrada: (3, 64, 64) RGB
│
└── ResNet18 (pré-treinada em ImageNet)
    ├── 4 estágios residuais (8 conv blocks com skip connections, BN, ReLU)
    └── Cabeça substituída: Dropout(0.3) → Linear(512 → 5)
```
**Parâmetros treináveis:** 11.179.077. Backbone fine-tunado ponta-a-ponta.

### Hiperparâmetros

| Hiperparâmetro | Olivetti (FaceCNN) | HACER (ResNet18) |
|---|---|---|
| Otimizador | Adam | Adam (weight decay 1e-4) |
| Learning rate inicial | 3e-3 | 3e-4 |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR |
| Loss | CrossEntropy | CrossEntropy com class weights |
| Batch size | 32 | 32 |
| Épocas | 60 | 25 |
| Seed | 42 | 42 |
| Device | CPU | CPU |

## 5. Resultados (execução real, 11/06/2026)

### 5.1. Resumo das métricas

| Métrica | Olivetti (FaceCNN) | HACER (ResNet18) |
|---|---|---|
| Tarefa | Reconhecimento de identidade (40 classes) | Reconhecimento de emoção (5 classes) |
| Chance aleatória | 2,5% | 20,0% |
| **Acurácia de teste** | **95,00%** (38/40) | **52,86%** (37/70) |
| Melhor val. acc. | 97,50% | 41,10% |
| F1-score macro (teste) | 0,9333 | 0,4298 |
| Precision macro (teste) | 0,9250 | 0,4533 |
| Recall macro (teste) | 0,9500 | 0,4343 |
| Tempo de treino | 50,1s (CPU) | 77,2s (CPU) |
| Parâmetros | 399 mil | 11,2 milhões |

### 5.2. Análise — Frente 1 (Olivetti / FaceCNN)

A CNN proposta do zero atingiu **95% no teste** — 38× acima da chance. Apenas
2 dos 40 indivíduos foram confundidos (IDs 12 e 28, confundidos com IDs 38 e
39). Isso confirma que a arquitetura `FaceCNN` (rasa, ≈400k parâmetros) é
suficiente para identificação facial em volumes pequenos de dados bem
controlados — cenário típico de uma base de beneficiários da Care Plus.

#### Curvas de treino
![Curvas Olivetti](../outputs/olivetti/training_curves.png)

#### Matriz de confusão (40×40)
![Confusão Olivetti](../outputs/olivetti/confusion_matrix.png)

### 5.3. Análise — Frente 2 (HACER / ResNet18 transfer learning)

A classificação de emoção é intrinsecamente mais difícil:
expressões variam pouco entre frames, há **severo desbalanceamento**
(`disgust`=18 imagens) e a base é pequena para um problema de 5 classes.

Resultados por emoção (test, 70 amostras):

| Emoção | Precision | Recall | F1 | Suporte |
|---|---|---|---|---|
| angry | 0,4348 | 0,7143 | 0,5405 | 14 |
| disgust | 0,0000 | 0,0000 | 0,0000 | 2 |
| happy | 0,8000 | 0,6000 | 0,6857 | 20 |
| neutral | 0,4762 | 0,5000 | 0,4878 | 20 |
| sad | 0,5556 | 0,3571 | 0,4348 | 14 |

- A **acurácia de 52,86% em 5 classes** é **2,6× a chance** e está dentro do
  esperado para CNN treinada em ~350 imagens com transfer learning.
- `happy` é a emoção mais bem reconhecida (F1=0,69) por ter o sinal visual
  mais distintivo (sorriso).
- `disgust` não foi reconhecida — só havia 2 amostras no teste e ~12 no treino,
  insuficientes mesmo com class weights altos (5,17×).
- O modelo overfita ao treino (89%) e generaliza para 53% no teste — esperado
  para amostragem pequena. Em produção, a Care Plus precisaria coletar pelo
  menos 1–2 mil imagens por classe.

#### Curvas de treino (HACER)
![Curvas HACER](../outputs/hacer/training_curves.png)

#### Matriz de confusão (5×5)
![Confusão HACER](../outputs/hacer/confusion_matrix.png)

## 6. Código

Repositório: <https://github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN>

Arquivos principais:

- **[`src/model.py`](../src/model.py)** — `FaceCNN` (própria) e `FaceResNet18`
  (transfer learning).
- **[`src/data.py`](../src/data.py)** — dataloaders Olivetti (grayscale) e
  HACER (RGB), ambos com split estratificado por classe.
- **[`src/train.py`](../src/train.py)** — loop de treino, class weights,
  scheduler, métricas e plots.
- **[`src/download_hacer.py`](../src/download_hacer.py)** — download do HACER
  do Kaggle usando `assets/kaggle.json`.
- **[`src/prepare_hacer.py`](../src/prepare_hacer.py)** — reorganiza HACER em
  `ImageFolder` por emoção.
- **[`src/make_pdf.py`](../src/make_pdf.py)** — gera este PDF.
- **[`src/requirements.txt`](../src/requirements.txt)** — dependências.
- **[`README.md`](../README.md)** — instruções de execução.

### Como reproduzir

```bash
pip install -r src/requirements.txt

# Frente 1: Olivetti (sem precisar do Kaggle)
python -m src.train --mode demo --model facecnn --epochs 60 --batch-size 32 --lr 3e-3 --output-dir outputs/olivetti

# Frente 2: HACER (precisa de assets/kaggle.json preenchido)
python -m src.download_hacer
python -m src.prepare_hacer
python -m src.train --mode hacer --data data/hacer_emotion --model resnet18 --epochs 25 --batch-size 32 --lr 3e-4 --output-dir outputs/hacer

# Gerar este PDF
python -m src.make_pdf
```

## 7. Link do repositório

<https://github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN>

## 8. Conclusão

Entregamos uma solução com **duas frentes de CNN** alinhadas ao cliente Care Plus:

1. **Identificação biométrica** (FaceCNN, **95% test acc** em Olivetti) — viável
   para autenticar beneficiários em telemedicina/quiosques.
2. **Reconhecimento de emoção** (ResNet18 transfer learning, **52,86% test acc**
   em HACER) — base para um módulo de apoio à avaliação de bem-estar mental
   durante teleconsulta.

Ambas as arquiteturas são CNNs (cumprindo o requisito do professor),
**treinam em menos de 90 segundos em CPU** e produzem todos os artefatos
exigidos pela rubrica da sprint. O próximo passo é coleta de dados próprios
da Care Plus (com consentimento explícito e cuidados LGPD por se tratar de
biometria) para subir a acurácia de emoção em produção.
