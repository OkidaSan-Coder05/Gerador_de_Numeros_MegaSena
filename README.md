# Mega Sena Lottery Predictor with PyTorch

## Descrição

Este projeto implementa uma Rede Neural Artificial utilizando **PyTorch** para aprender relações entre concursos anteriores da Mega Sena e gerar uma previsão baseada nos dados de treinamento.

> **Aviso**
>
> Este projeto possui finalidade exclusivamente **educacional**. Os sorteios da Mega Sena são projetados para serem aleatórios e uma rede neural **não é capaz de prever números vencedores de forma confiável**. O objetivo é praticar conceitos de Deep Learning utilizando um conjunto de dados simples.

---

# Tecnologias

- Python 3.10+
- PyTorch

---

# Conceitos utilizados

- Deep Learning
- Redes Neurais Artificiais
- Regressão
- Normalização de Dados
- Função de Perda (MSELoss)
- Adam Optimizer
- Inferência de Modelos

---

# Estrutura do Projeto

```text
mega-sena-pytorch/
│
├── lottery_predictor.py
├── README.md
├── requirements.txt
├── .gitignore
```

---

# Como executar

## 1. Clone o repositório

```bash
git clone https://github.com/OkidaSan-Coder05/Gerador_de_Numeros_MegaSena
```

## 2. Entre na pasta

```bash
cd Gerador_de_Numeros_MegaSena
```

## 3. Instale as dependências

### Windows

```bash
py -m pip install -r requirements.txt
```

### Linux/macOS

```bash
python3 -m pip install -r requirements.txt
```

---

## 4. Execute o projeto

### Windows

```bash
py lottery_predictor.py
```

### Linux/macOS

```bash
python3 lottery_predictor.py
```

---

# O programa realiza

- Carregamento dos dados de treinamento
- Normalização dos dados
- Construção da Rede Neural
- Treinamento do modelo
- Cálculo da Loss
- Predição de um novo conjunto de números

---

# Exemplo de saída

```text
Epoch 0 | Loss 0.130825

Epoch 200 | Loss 0.010215

Epoch 400 | Loss 0.003951

...

Predicted numbers:

tensor([[ 7, 15, 28, 34, 42, 58]], dtype=torch.int32)
```

---

# Dependências

As dependências do projeto encontram-se em:

```text
requirements.txt
```

Conteúdo:

```text
torch
```

---

GitHub:

https://github.com/OkidaSan-Coder05