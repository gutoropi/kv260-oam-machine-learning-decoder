
---

```markdown
# 🚀 Arquitetura Híbrida: VS Code + Google Colab

Este projeto utiliza uma arquitetura mista de desenvolvimento, combinando a velocidade e organização do desenvolvimento local no **VS Code** com o poder de processamento em nuvem do **Google Colab** (via extensão oficial).

## 📂 Estrutura do Projeto

A organização dos arquivos reflete a separação de ambientes (Local vs. Nuvem):

📁 kv260-oam-machine-learning-decoder/
├── 📄 dataset_utils.py     # Funções, classes e lógica de carregamento
├── 📓 main.ipynb           # Scripts de execução primária
├── 📓 train.ipynb          # Treinamento de modelos
├── 📄 pyproject.toml       # Detalhes do projeto
├── 📄 uv.lock              # Arquivo uv para gerenciar dependências
└── 📁 .venv/               # Ambiente virtual Python (Ignorado no Git)
```

## ⚙️ Dinâmica de Execução (Dois Ambientes)

Por estarmos usando a extensão do Colab no VS Code, o código é processado em dois "cérebros" diferentes, dependendo do tipo de arquivo:

### 1. Arquivos `.py` (Ambiente Local)

* **Onde rodam:** No hardware da sua própria máquina.
* **Ambiente:** Utilizam o ambiente virtual local (`.venv`).
* **Como configurar:**
1. Inicialize o projeto: `uv init`
2. Crie o ambiente: `uv venv`
3. Baixe as dependências: `uv sync`
4. Ative-o (se necessário): `.venv\Scripts\activate` (Windows) ou `source .venv/bin/activate` (Mac/Linux).
5. No VS Code, selecione o `.venv` como o interpretador Python padrão.



### 2. Arquivos `.ipynb` (Ambiente Nuvem / Colab)

* **Onde rodam:** Nos servidores do Google (CPU/GPU).
* **Ambiente:** O kernel remoto do Colab (não enxerga o `.venv` local).
* **Como usar:** No canto superior direito do notebook no VS Code, altere o kernel para **Google Colab** e conecte-se à sua conta.

---

## 🔄 Sincronização via Google Drive

Como o kernel do Colab roda nos servidores do Google, ele não tem acesso natural à pasta deste projeto no seu computador. Para que os notebooks (`.ipynb`) consigam importar as funções dos scripts locais (`.py`), utilizamos o **Google Drive para Desktop**.

**Como funciona o fluxo:**

1. A pasta deste projeto está salva dentro da pasta sincronizada do Google Drive no computador.
2. Qualquer alteração salva no VS Code (ex: editar o `dataset_utils.py`) é sincronizada para a nuvem quase instantaneamente pelo app do Drive.
3. No notebook (Colab), montamos o Drive e apontamos o sistema para ler essa pasta.

**Código de inicialização nos notebooks (`.ipynb`):**

```python
from google.colab import drive
import sys

# Conecta o Drive à sessão do Colab
drive.mount('/content/drive')

# Adiciona a pasta do projeto ao Path (Ajuste o caminho conforme o seu Drive)
sys.path.append('/content/drive/MyDrive/caminho/para/este/projeto')

# Agora os imports locais funcionam perfeitamente na nuvem!
import utils

```

---

## 🛠️ Dicas de Desenvolvimento

### Lidando com o Cache de Importação (Autoreload)

Quando você altera um arquivo `.py` localmente (e o Drive sincroniza), o Python no Colab não atualiza a função automaticamente devido ao cache. Para forçar a atualização, use as ferramentas nativas do Python:

```python
%load_ext autoreload
%autoreload 2
```
E para que possa ser executados os comandos, é necessário atualizar o IPython do Colab com o seguinte código:
```python
!pip install IPython --upgrade
```
*(Nota: Evite usar os magic commands `%load_ext autoreload` caso a extensão do VS Code apresente falhas de sincronia de sintaxe, prefira o `importlib`).*

### Instalação Limpa de Pacotes na Nuvem

Para instalar dependências no kernel do Colab sem poluir visualmente o notebook com barras de download, utilize o modo silencioso do `pip`:

```bash
!pip install nome_do_pacote -q
```