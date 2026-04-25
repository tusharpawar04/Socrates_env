# SOCRATES Quick Start Guide

## 🚀 Get Running in 5 Minutes

### Prerequisites
- Python 3.9+
- pip
- (Optional) Docker
- (Optional) GPU for training

---

## Option 1: Local Development (Fastest)

### Step 1: Install Dependencies
```bash
cd socrates_env

# Install core dependencies
pip install fastapi uvicorn websockets pydantic pyyaml

# Install optional dependencies for better performance
pip install sentence-transformers numpy scikit-learn

# Install visualization tools
pip install matplotlib
```

### Step 2: Test the Environment
```bash
# Test import
python -c "from server.environment import SocratesEnvironment; print('✓ Import OK')"

# Test reset
python -c "
from server.environment import SocratesEnvironment
env = SocratesEnvironment()
obs = env.reset()
print(f'✓ Reset OK - Student says: {obs.student_response[:50]}...')
"

# Test step
python -c "
from server.environment import SocratesEnvironment
from models import SocratesAction
env = SocratesEnvironment()
obs = env.reset()
obs = env.step(SocratesAction(question='What do you think about that?'))
print('✓ Step OK')
"
```

### Step 3: Generate Demo Artifacts
```bash
# Generate all demo materials
python generate_demo_artifacts.py

# Generate visualizations
python create_visualizations.py

# Check results
ls -lh results/
```

### Step 4: Run the Server
```bash
# Start server
uvicorn server.app:app --host 0.0.0.0 --port 7860

# In another terminal, test it
curl http://localhost:7860/health

# Or visit in browser
open http://localhost:7860
```

### Step 5: Test the Client
```bash
# In another terminal
python -c "
from client import SocratesEnv
from models import SocratesAction

with SocratesEnv('ws://localhost:7860/ws') as env:
    obs = env.reset('foundation')
    print(f'Student: {obs.student_response}')
    
    obs, reward, done, info = env.step(
        SocratesAction(question='What do you think happens when you try that?')
    )
    print(f'Reward: {reward:.3f}')
    print(f'Student: {obs.student_response}')
"
```

---

## Option 2: Docker (Production)

### Step 1: Build Image
```bash
cd socrates_env
docker build -t socrates-env -f server/Dockerfile .
```

### Step 2: Run Container
```bash
docker run -d -p 7860:7860 --name socrates socrates-env
```

### Step 3: Test
```bash
# Wait for startup
sleep 10

# Test health
curl http://localhost:7860/health

# Test reset
curl -X POST http://localhost:7860/reset

# View in browser
open http://localhost:7860
```

### Step 4: Stop Container
```bash
docker stop socrates
docker rm socrates
```

---

## Option 3: HuggingFace Spaces (Cloud)

### Step 1: Create Space
1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Name: `socrates-teaching-env`
4. SDK: Docker
5. Visibility: Public

### Step 2: Push Code
```bash
# Clone your space
git clone https://huggingface.co/spaces/YOUR_USERNAME/socrates-teaching-env
cd socrates-teaching-env

# Copy files
cp -r ../socrates_env/* .

# Commit and push
git add .
git commit -m "Initial commit: SOCRATES v1.0.0"
git push
```

### Step 3: Wait for Build
- HF will automatically build and deploy
- Check logs for any errors
- Space will be live at: `https://huggingface.co/spaces/YOUR_USERNAME/socrates-teaching-env`

---

## Running Baseline Evaluation

```bash
cd socrates_env

# Make sure server is running
uvicorn server.app:app --host 0.0.0.0 --port 7860 &

# Wait for startup
sleep 5

# Run evaluation
python -m training.baseline_eval

# Results will be saved to results/baseline_results.json
```

---

## Running Training (GPU Required)

```bash
cd socrates_env

# Install training dependencies
pip install trl unsloth torch transformers wandb

# Make sure server is running
uvicorn server.app:app --host 0.0.0.0 --port 7860 &

# Start training
python -m training.train_grpo

# Monitor with wandb (if enabled)
# Results will be saved to checkpoints/
```

---

## Interactive Demo

### Python REPL
```python
from client import SocratesEnv
from models import SocratesAction

# Connect to environment
env = SocratesEnv('ws://localhost:7860/ws')

# Start episode
obs = env.reset('foundation')
print(f"Concept: {obs.concept_description}")
print(f"Student: {obs.student_response}")

# Ask questions
obs, reward, done, info = env.step(
    SocratesAction(question="How do you think computers store numbers?")
)
print(f"Reward: {reward:.3f}")
print(f"Student: {obs.student_response}")

# Continue...
obs, reward, done, info = env.step(
    SocratesAction(question="Can you think of a number that repeats forever in decimal?")
)
print(f"Reward: {reward:.3f}")
print(f"Student: {obs.student_response}")

# Close
env.close()
```

### Jupyter Notebook
```python
# Install jupyter
pip install jupyter

# Start notebook
jupyter notebook

# Create new notebook and run:
from client import SocratesEnv
from models import SocratesAction
import json

env = SocratesEnv('ws://localhost:7860/ws')
obs = env.reset('foundation')

# Interactive loop
while not obs.done:
    print(f"\nStudent: {obs.student_response}")
    print(f"Confidence: {obs.student_confidence}")
    print(f"Steps remaining: {obs.steps_remaining}")
    
    question = input("Your question: ")
    obs, reward, done, info = env.step(SocratesAction(question=question))
    
    print(f"Reward: {reward:.3f}")
    print(f"Breakdown: {json.dumps(info['reward_breakdown'], indent=2)}")

print(f"\nFinal result: {'Success!' if obs.success else 'Failed'}")
env.close()
```

---

## Troubleshooting

### Import Errors
```bash
# If you get "No module named 'pydantic'"
pip install pydantic

# If you get "No module named 'fastapi'"
pip install fastapi uvicorn

# If you get "No module named 'websockets'"
pip install websockets

# Install all at once
pip install -r server/requirements.txt
```

### Server Won't Start
```bash
# Check if port 7860 is already in use
lsof -i :7860  # On Mac/Linux
netstat -ano | findstr :7860  # On Windows

# Kill existing process
kill -9 <PID>  # On Mac/Linux
taskkill /PID <PID> /F  # On Windows

# Try different port
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### Client Connection Fails
```bash
# Make sure server is running
curl http://localhost:7860/health

# Check WebSocket endpoint
curl http://localhost:7860/ws

# Try HTTP client instead
python -c "
import requests
r = requests.post('http://localhost:7860/reset')
print(r.json())
"
```

### Docker Build Fails
```bash
# Check Dockerfile exists
ls -lh server/Dockerfile

# Build with verbose output
docker build -t socrates-env -f server/Dockerfile . --progress=plain

# Check logs
docker logs socrates
```

### Embeddings Not Working
```bash
# Install sentence-transformers
pip install sentence-transformers

# If that fails, environment will fall back to TF-IDF
pip install scikit-learn

# If that fails, environment will use pure Python word overlap
# (no additional dependencies needed)
```

---

## Common Tasks

### View All Concepts
```python
from server.concepts import ConceptBank
bank = ConceptBank.load("./concepts")
for concept_id, concept in bank.concepts.items():
    print(f"{concept_id}: {concept.description}")
```

### Test Reward Signals
```python
from server.environment import SocratesEnvironment
from models import SocratesAction

env = SocratesEnvironment()
obs = env.reset()

# Test good question
obs = env.step(SocratesAction(question="How do you think computers store numbers?"))
print(f"Good question reward: {obs._reward:.3f}")
print(f"Breakdown: {obs._info['reward_breakdown']}")

# Test bad question (direct answer)
env.reset()
obs = env.step(SocratesAction(question="It's because of IEEE 754 floating point representation, right?"))
print(f"Bad question reward: {obs._reward:.3f}")
print(f"Breakdown: {obs._info['reward_breakdown']}")
```

### Run Single Episode
```python
from training.rollout import run_episode
from client import SocratesEnv

env = SocratesEnv('ws://localhost:7860/ws')
trajectory = run_episode(env, task='foundation', max_steps=12)

print(f"Total reward: {trajectory['total_reward']:.3f}")
print(f"Success: {trajectory['success']}")
print(f"Steps: {len(trajectory['steps'])}")
```

---

## Next Steps

1. **Explore the Environment**
   - Try different concepts
   - Test different question types
   - Observe reward signals

2. **Run Baseline Evaluation**
   - Establish reference scores
   - Generate baseline dialogues
   - Create visualizations

3. **Train a Model** (if GPU available)
   - Start with 100 episodes
   - Monitor reward curves
   - Compare to baseline

4. **Deploy to Production**
   - Build Docker image
   - Deploy to HF Spaces
   - Share with community

---

## Resources

- **Documentation**: See README.md
- **Blog Post**: See BLOG_POST.md
- **Demo Script**: See DEMO_SCRIPT.md
- **Analysis**: See PROJECT_ANALYSIS.md
- **Checklist**: See SUBMISSION_CHECKLIST.md

---

## Support

If you encounter issues:

1. Check the troubleshooting section above
2. Review the error message carefully
3. Check that all dependencies are installed
4. Verify the server is running
5. Try the Docker option if local setup fails

---

**Happy Socratic Teaching! 🏛️**
