pip install -r requirements.txt
uvicorn main:app --reload --port 8000
open http://localhost:8000   (agent1..4 / mgr2 / mgr1 / exec, password demo123)
Optional: SCORE_MODE=ml  DATABASE_URL=postgresql://user:pw@localhost/recoveriq
