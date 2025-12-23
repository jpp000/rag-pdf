# RAG PDF - Sistema de Perguntas e Respostas com PDFs

Sistema de **RAG (Retrieval-Augmented Generation)** que permite fazer perguntas sobre documentos PDF usando modelos de linguagem locais com Ollama e busca semântica com FAISS.

## 📋 Sobre o Projeto

Este projeto implementa um sistema RAG completo que:

1. **Carrega documentos PDF** de uma base de conhecimento
2. **Processa e divide** os documentos em chunks menores
3. **Gera embeddings** usando modelos locais do Ollama
4. **Armazena** os embeddings em um banco de vetores (FAISS)
5. **Busca** documentos relevantes baseado em similaridade semântica
6. **Gera respostas** usando um LLM local (Ollama) com o contexto encontrado

## 🛠️ Tecnologias Utilizadas

### Frameworks e Bibliotecas
- **[LangChain](https://www.langchain.com/)** - Framework para desenvolvimento de aplicações com LLMs
- **[FAISS](https://github.com/facebookresearch/faiss)** - Biblioteca do Facebook para busca eficiente de similaridade em vetores
- **[Ollama](https://ollama.ai/)** - Ferramenta para executar modelos de linguagem localmente

### Modelos
- **LLM**: `llama3.2:1b` - Modelo de linguagem para geração de respostas
- **Embeddings**: `nomic-embed-text` - Modelo para geração de embeddings vetoriais

### Python Packages
- `langchain-ollama` - Integração LangChain com Ollama
- `langchain-community` - Integrações da comunidade LangChain
- `langchain-classic` - Componentes clássicos do LangChain
- `faiss-cpu` - FAISS para CPU (ou `faiss-gpu` para GPU)
- `python-dotenv` - Gerenciamento de variáveis de ambiente

## 🏗️ Arquitetura

```
┌─────────────────┐
│   PDF Files     │
│ (knowledge-base)│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Load & Split   │
│   Documents     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Generate      │
│   Embeddings    │
│  (Ollama)       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Store Vectors  │
│    (FAISS)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  User Question  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Search Similar │
│   Documents     │
│  (FAISS)        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Generate       │
│   Answer        │
│  (Ollama LLM)   │
└─────────────────┘
```

## 📦 Pré-requisitos

1. **Python 3.8+**
2. **Ollama instalado e rodando**
   - macOS: `brew install ollama` ou baixe em [ollama.ai](https://ollama.ai)
   - Linux/Windows: Siga as instruções em [ollama.ai/download](https://ollama.ai/download)

3. **Modelos do Ollama baixados**:
   ```bash
   ollama pull llama3.2:1b
   ollama pull nomic-embed-text
   ```

## 🚀 Instalação

1. **Clone o repositório** (ou navegue até o diretório do projeto)

2. **Crie um ambiente virtual**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # No Windows: .venv\Scripts\activate
   ```

3. **Instale as dependências**:
   ```bash
   pip install langchain-ollama langchain-community langchain-classic faiss-cpu python-dotenv
   ```

   **Nota**: Se você tiver GPU NVIDIA, pode instalar `faiss-gpu` em vez de `faiss-cpu`:
   ```bash
   pip install faiss-gpu
   ```

4. **Configure o ambiente** (opcional):
   Crie um arquivo `.env` na raiz do projeto se precisar de configurações específicas.

## 📁 Estrutura do Projeto

```
rag-pdf/
├── knowledge-base/          # Diretório com os PDFs
│   └── *.pdf
├── faiss_index/             # Índice FAISS (gerado automaticamente)
│   ├── index.faiss
│   └── index.pkl
├── create_database.py       # Script para criar o banco de vetores
├── main.py                  # Script principal (perguntas e respostas)
├── .env                     # Variáveis de ambiente (opcional)
└── README.md                # Este arquivo
```

## 🎯 Como Usar

### 1. Preparar a Base de Conhecimento

Coloque seus arquivos PDF na pasta `knowledge-base/`:
```bash
mkdir knowledge-base
# Copie seus PDFs para knowledge-base/
```

### 2. Criar o Banco de Vetores

Execute o script para processar os PDFs e criar o índice FAISS:
```bash
python create_database.py
```

Este script irá:
- Carregar todos os PDFs da pasta `knowledge-base/`
- Dividir os documentos em chunks de 2000 caracteres (com overlap de 500)
- Gerar embeddings usando `nomic-embed-text`
- Salvar o índice FAISS em `faiss_index/`

**Saída esperada**:
```
Created 19 chunks
Database created
```

### 3. Fazer Perguntas

Execute o script principal:
```bash
python main.py
```

Digite sua pergunta quando solicitado:
```
Digite sua pergunta: quantos cursos existem no treinamento?
```

O sistema irá:
1. Buscar os 5 documentos mais similares
2. Verificar se o score de similaridade é >= 50%
3. Gerar uma resposta baseada no contexto encontrado

## ⚙️ Configurações

### Parâmetros de Chunking (`create_database.py`)
- `chunk_size=2000`: Tamanho máximo de cada chunk
- `chunk_overlap=500`: Sobreposição entre chunks

### Parâmetros de Busca (`main.py`)
- `k=5`: Número de documentos a retornar na busca
- `threshold=0.5`: Score mínimo de similaridade (50%)

### Modelos
Você pode alterar os modelos editando os arquivos:
- **LLM**: Altere `llama3.2:1b` em `main.py`
- **Embeddings**: Altere `nomic-embed-text` em ambos os arquivos

## 🔍 Como Funciona

### Processo de Indexação
1. **Carregamento**: PDFs são carregados usando `PyPDFDirectoryLoader`
2. **Divisão**: Textos são divididos em chunks menores para melhor processamento
3. **Embedding**: Cada chunk é convertido em um vetor numérico usando Ollama
4. **Armazenamento**: Vetores são armazenados no FAISS para busca rápida

### Processo de Consulta
1. **Pergunta do usuário**: É convertida em embedding
2. **Busca semântica**: FAISS encontra os documentos mais similares
3. **Filtro de relevância**: Apenas documentos com score >= 50% são considerados
4. **Geração**: O LLM gera uma resposta baseada no contexto encontrado

## 🎨 Exemplo de Uso

```bash
$ python main.py
Digite sua pergunta: O que é Python Impressionador?
Score de similaridade do melhor match: 78.45%
Resposta: O Python Impressionador é um treinamento completo que vai desde o nível básico até o mais avançado...
```

## 🐛 Troubleshooting

### Erro: "Could not import faiss"
```bash
pip install faiss-cpu
# ou
pip install faiss-gpu  # Se tiver GPU NVIDIA
```

### Erro: "Model not found"
Certifique-se de que os modelos estão baixados:
```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

### Erro: "Ollama connection refused"
Certifique-se de que o Ollama está rodando:
```bash
ollama serve
```

### Scores muito baixos
- Verifique se os PDFs foram processados corretamente
- Tente ajustar o threshold em `main.py`
- Considere aumentar o `chunk_size` em `create_database.py`

## 📝 Notas

- O sistema usa **modelos locais**, então não há custos de API
- Todos os dados ficam na sua máquina (privacidade garantida)
- O primeiro processamento pode demorar dependendo do tamanho dos PDFs
- Para grandes volumes de documentos, considere usar GPU

## 🔄 Atualizar a Base de Conhecimento

Para adicionar novos PDFs:
1. Coloque os novos PDFs em `knowledge-base/`
2. Execute `python create_database.py` novamente
3. O índice será recriado com todos os documentos

## 📚 Recursos Adicionais

- [Documentação LangChain](https://python.langchain.com/)
- [Documentação Ollama](https://github.com/ollama/ollama)
- [Documentação FAISS](https://github.com/facebookresearch/faiss)

## 📄 Licença

Este projeto é de código aberto e está disponível para uso livre.

---

**Desenvolvido com ❤️ usando LangChain, Ollama e FAISS**

