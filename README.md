# Dataset Intelligence Agent

An enterprise-grade multi-agent AI application built with LangGraph for autonomous dataset discovery, preprocessing, exploratory data analysis, and report generation.

## Project Overview

The Dataset Intelligence Agent is a sophisticated AI workflow that processes natural language requests to:
- Discover relevant datasets from various sources
- Preprocess and clean datasets
- Perform exploratory data analysis (EDA)
- Generate comprehensive reports
- Provide cleaned datasets with detailed documentation

This is **NOT** a chatbot. It is an autonomous AI workflow where multiple specialized agents collaborate to complete complex data intelligence tasks using LangGraph's state management and orchestration capabilities.

## Architecture Overview

The application follows a clean architecture pattern with clear separation of concerns:

- **Agents Layer**: Specialized AI agents for specific tasks (dataset discovery, preprocessing, EDA, reporting)
- **Graph Layer**: LangGraph workflow orchestration with shared state management
- **Tools Layer**: Reusable tools and utilities for data operations
- **Data Layer**: Structured storage for raw and cleaned datasets
- **Reports Layer**: Generated analysis reports and visualizations

The architecture is designed for extensibility, allowing new agents to be added without modifying the core workflow structure.

## Folder Structure

```
dataset-intelligence-agent/
│
├── app.py                          # Application entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .env.example                    # Environment variables template
│
├── agents/                         # AI agent implementations
│   └── __init__.py
│
├── graph/                          # LangGraph workflow definitions
│   ├── __init__.py
│   ├── state.py                    # Shared state definition (TypedDict)
│   └── workflow.py                 # LangGraph StateGraph initialization
│
├── tools/                          # Reusable tools and utilities
│   └── __init__.py
│
├── datasets/                       # Dataset storage
│   ├── raw/                        # Original downloaded datasets
│   └── cleaned/                    # Preprocessed and cleaned datasets
│
├── reports/                        # Generated analysis reports
│
└── logs/                           # Application logs
```

## Installation

### Prerequisites
- Python 3.12 or higher
- OpenAI API key
- Git (optional, for version control)

### Setup Steps

1. **Clone or navigate to the project directory**
   ```bash
   cd dataset-intelligence-agent
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**

   On Windows:
   ```bash
   venv\Scripts\activate
   ```

   On macOS/Linux:
   ```bash
   source venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your_actual_api_key_here
   ```

## Running

### Initialize the Application

```bash
python app.py
```

Expected output:
```
Dataset Intelligence Agent initialized successfully.
```

### Future Agent Execution

Once agents are implemented, the workflow will be executed through the LangGraph graph defined in `graph/workflow.py`. The execution flow will be:
1. User provides a natural language query
2. Query is processed through the LangGraph state machine
3. Specialized agents collaborate to complete the task
4. Results are stored in the appropriate directories (datasets, reports, logs)

## Technologies

### Core Framework
- **LangGraph**: Stateful, multi-actor applications with LLMs
- **LangChain**: Framework for developing applications powered by language models
- **LangChain OpenAI**: OpenAI integration for LangChain

### AI/ML
- **OpenAI GPT-5.5**: Advanced language model for agent reasoning
- **Scikit-learn**: Machine learning utilities for data analysis

### Data Processing
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Matplotlib**: Data visualization

### Data Sources
- **KaggleHub**: Access to Kaggle datasets

### Reporting
- **ReportLab**: PDF report generation

### Utilities
- **python-dotenv**: Environment variable management
- **Pydantic**: Data validation and settings management

## Future Agents

The following agents are planned for implementation:

1. **Query Analysis Agent**
   - Parses natural language requests
   - Extracts keywords and domain information
   - Identifies task requirements

2. **Dataset Discovery Agent**
   - Searches for relevant datasets
   - Evaluates dataset quality and relevance
   - Ranks candidate datasets

3. **Dataset Selection Agent**
   - Selects the most appropriate dataset
   - Downloads dataset to `datasets/raw/`
   - Validates dataset integrity

4. **Data Preprocessing Agent**
   - Handles missing values
   - Removes duplicates
   - Standardizes formats
   - Saves cleaned dataset to `datasets/cleaned/`

5. **Exploratory Data Analysis Agent**
   - Performs statistical analysis
   - Generates visualizations
   - Identifies patterns and insights
   - Creates EDA summary

6. **Report Generation Agent**
   - Compiles analysis results
   - Generates comprehensive reports
   - Creates PDF reports in `reports/`
   - Documents preprocessing steps

7. **Quality Assurance Agent**
   - Validates results
   - Checks for errors
   - Ensures data integrity
   - Logs all operations

## Development Guidelines

- Follow clean architecture principles
- Maintain separation of concerns
- Add comprehensive comments to all code
- Use professional coding standards
- Ensure extensibility for future agents
- Implement proper error handling
- Log all operations for debugging

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Contact

[Add contact information here]
