from fastapi import APIRouter, HTTPException, Depends, Security
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from typing import List, Dict, Any, Optional
from sqlmodel import Session, select
from sqlalchemy import func
from datetime import datetime
import json
import asyncio
import secrets
import uuid
from pydantic import BaseModel
from app.schemas.workflow import (
    WorkflowExecutionRequest,
    WorkflowExecutionResponse,
    ExecutionLog,
    HealthResponse,
    QdrantTestResponse
)
from app.core.langgraph_builder import LangGraphBuilder
from app.services.qdrant_service import qdrant_service
from app.services.llm_service import llm_service
from app.core.config import settings
import logging
from app.db.database import (
    ChatMessage, Agent, AgentExecution, 
    engine, save_message, get_chat_history,
    save_agent, get_all_agents_for_user,
    get_agent_by_id, update_agent_graph , get_unique_threads
)
import time

logger = logging.getLogger(__name__)

def get_db():
    """Dependency : fournit une session SQLModel"""
    with Session(engine) as session:
        yield session

router = APIRouter(prefix="/api", tags=["workflow"])

# On définit la structure reçue
class AgentCreate(BaseModel):
    name: str
    description: str
    user_id: int

@router.post("/NewAgent")
async def create_agent(new_agent_data: AgentCreate):
    # On déballe les données pour correspondre à ta fonction save_agent
    agent = save_agent(
        name=new_agent_data.name, 
        description=new_agent_data.description, 
        user_id=new_agent_data.user_id
    )
    return agent
class GraphUpdate(BaseModel):
    nodes: list
    edges: list

@router.put("/agents/{agent_id}/graph")
async def update_agent_graph_endpoint(agent_id: int, graph_data: GraphUpdate):
    # Convert lists back to a JSON string or store them appropriately
    graph_str = json.dumps({"nodes": graph_data.nodes, "edges": graph_data.edges})
    agent = update_agent_graph(agent_id, graph_str)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent non trouvé")
    return {"status": "success", "message": "Graph mis à jour"}

@router.get("/agents/{agent_id}/graph")
async def get_agent_graph_endpoint(agent_id: int):
    agent = get_agent_by_id(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent non trouvé")
    
    # Renvoyer le graph_data s'il existe et n'est pas vide
    if agent.graph_data:
        try:
            parsed = json.loads(agent.graph_data)
            return parsed
        except json.JSONDecodeError:
            return {"nodes": [], "edges": []}
    return {"nodes": [], "edges": []}

@router.post("/execute/stream")
async def execute_workflow_stream(request: WorkflowExecutionRequest):
    """
    Exécute un workflow d'agent en Streaming (SSE)
    """
    try:
        history = get_chat_history(request.thread_id)
        logger.info(f"Exécution workflow STREAM - Input: {request.input[:100]}...")
        
        # 1. Préparation de l'input
        history_list = [{"role": m.role, "content": m.content} for m in history]

        builder = LangGraphBuilder(
            nodes=request.nodes,
            edges=request.edges,
            collection=request.collection
        )
        graph = builder.build()
      
        initial_state = {
            "input": request.input,
            "history": history_list,
            "documents": [],
            "context": "",
            "output": "",
            "logs": [],
            "intermediate_results": {}
        }

        # 3. Le Générateur d'événements
        async def event_generator():
            final_output = ""
            
            try:
                logger.info("Démarrage du flux LangGraph...")
                
                # On utilise stream() au lieu de invoke()
                # stream_mode="values" renvoie l'état complet après chaque nœud
                for event in graph.stream(initial_state, stream_mode="values"):
                    
                    # On envoie un log ou une mise à jour au front pour faire patienter
                    yield f"data: {json.dumps({'type': 'update', 'message': 'Traitement en cours...'})}\n\n"
                    
                    # On met à jour l'output final si le nœud LLM a généré quelque chose
                    if "output" in event and event["output"]:
                        final_output = event["output"]
                        # Si tu as réussi à faire du token-by-token dans ton LLM, 
                        # c'est ici que tu yield les morceaux de texte (chunks)

                # 4. Envoi du résultat final au format JSON stringifié
                yield f"data: {json.dumps({'type': 'final', 'result': final_output})}\n\n"
                
                # 5. FIN DU FLUX : C'est SEULEMENT ICI qu'on sauvegarde en base de données !
                logger.info("Sauvegarde dans la base de données...")
                if request.user_id and request.agent_id:
                    save_message(request.thread_id, "user", request.input, user_id=request.user_id, agent_id=request.agent_id)
                    save_message(request.thread_id, "assistant", final_output, user_id=request.user_id, agent_id=request.agent_id)
                else:
                    logger.warning("Agent ID ou User ID manquant, message non sauvegardé.")

                yield "data: [DONE]\n\n"
                
            except Exception as stream_e:
                logger.error(f"Erreur pendant le stream : {str(stream_e)}")
                yield f"data: {json.dumps({'type': 'error', 'error': str(stream_e)})}\n\n"

        # On retourne la réponse en streaming
        return StreamingResponse(event_generator(), media_type="text/event-stream")

    except Exception as e:
        logger.error(f"Erreur initiale du workflow : {str(e)}", exc_info=True)
        # Si ça plante avant même de commencer le stream
        return {"status": "error", "error": str(e)}

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Vérifie l'état du backend
    
    Retourne:
    - Status général
    - Connexion Qdrant
    - Modèle LLM configuré
    - Modèle d'embeddings configuré
    """
    try:
        qdrant_connected = qdrant_service.test_connection()
        
        return HealthResponse(
            status="ok" if qdrant_connected else "degraded",
            qdrant_connected=qdrant_connected,
            hf_model=settings.HF_MODEL,
            embedding_model=settings.EMBEDDING_MODEL
        )
    except Exception as e:
        logger.error(f"Erreur health check : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/test-qdrant", response_model=QdrantTestResponse)
async def test_qdrant():
    """
    Teste la connexion Qdrant et liste les collections disponibles
    """
    try:
        collections = qdrant_service.list_collections()
        
        return QdrantTestResponse(
            status="ok",
            collections=collections,
            default_collection=settings.DEFAULT_COLLECTION
        )
    except Exception as e:
        logger.error(f"Erreur test Qdrant : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/test-search")
async def test_search(query: str, collection: str = "e5", top_k: int = 3):
    """
    Teste la recherche vectorielle directement
    
    - **query**: Texte de recherche
    - **collection**: Collection à interroger (e5 ou api)
    - **top_k**: Nombre de résultats
    """
    try:
        results = qdrant_service.search(
            query=query,
            collection_name=collection,
            top_k=top_k
        )
        
        return {
            "status": "ok",
            "query": query,
            "collection": collection,
            "num_results": len(results),
            "results": results
        }
    except Exception as e:
        logger.error(f"Erreur test search : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/test-llm")
async def test_llm(prompt: str, temperature: float = 0.7, max_tokens: int = 500):
    """
    Teste le LLM directement
    
    - **prompt**: Texte à envoyer au LLM
    - **temperature**: Température (0-2)
    - **max_tokens**: Tokens maximum
    """
    try:
        response = llm_service.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return {
            "status": "ok",
            "prompt": prompt,
            "response": response,
            "model": settings.HF_MODEL
        }
    except Exception as e:
        logger.error(f"Erreur test LLM : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 0. Lister les agents d'un utilisateur
@router.get("/agents/{user_id}")
async def list_agents(user_id: int):
    agents = get_all_agents_for_user(user_id)
    # Transformer les agents pour ajouter le champ 'status' basé sur is_published
    result = []
    for agent in agents:
        agent_dict = {
            "id": agent.id,
            "name": agent.name,
            "description": agent.description,
            "status": "active" if agent.is_published else "idle",  # active = published, idle = not published
            "lastRun": agent.published_at.isoformat() if agent.published_at else None,
        }
        result.append(agent_dict)
    return result

# 1. Lister les conversations d'un utilisateur
@router.get("/conversations/{user_id}/{agent_id}")
async def list_conversations(user_id: str, agent_id: str):
    # SQL: SELECT DISTINCT thread_id FROM chatmessage WHERE user_id = :user_id
    threads = get_unique_threads(user_id, agent_id)
    return {"threads": threads}

# 2. Récupérer les messages d'une conversation précise
@router.get("/history/{thread_id}")
async def get_history(thread_id: str):
    messages = get_chat_history(thread_id)
    return {"messages": messages}

# --- Publication ---

def generate_agent_key() -> str:
    """Génère une clé API unique du type : ao_live_7fb8e..."""
    random_string = secrets.token_urlsafe(32)
    return f"ao_live_{random_string}"

@router.post("/agents/{agent_id}/publish")
async def publish_agent(agent_id: int, db: Session = Depends(get_db)):
    """Publie un agent et génère (ou recycyle) sa clé API privée."""
    agent = db.get(Agent, agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent introuvable")

    # On ne génère la clé que si elle n'existe pas déjà
    if not agent.api_key:
        agent.api_key = generate_agent_key()

    agent.is_published = True
    agent.published_at = datetime.utcnow()

    db.add(agent)
    db.commit()
    db.refresh(agent)

    return {
        "message": "Agent publié avec succès",
        "api_key": agent.api_key,  # À n'afficher qu'une seule fois au client !
        "endpoint": f"/api/execute/{agent.id}"
    }

@router.post("/agents/{agent_id}/unpublish")
async def unpublish_agent(agent_id: int, db: Session = Depends(get_db)):
    """Dépublie un agent."""
    agent = db.get(Agent, agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent introuvable")

    agent.is_published = False
    # On garde la clé API au cas où l'utilisateur veut republier

    db.add(agent)
    db.commit()
    db.refresh(agent)

    return {
        "message": "Agent dépublié avec succès",
        "status": "idle"
    }


# Endpoint pour supprimer un agent et ses données liées
@router.delete("/agents/{agent_id}")
async def delete_agent(agent_id: int, db: Session = Depends(get_db)):
    """Supprime un agent ainsi que ses messages et logs d'exécution associés."""
    agent = db.get(Agent, agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent introuvable")

    # Supprimer les messages liés
    msgs = db.exec(select(ChatMessage).where(ChatMessage.agent_id == agent_id)).all()
    for m in msgs:
        db.delete(m)

    # Supprimer les logs d'exécution liés
    execs = db.exec(select(AgentExecution).where(AgentExecution.agent_id == agent_id)).all()
    for e in execs:
        db.delete(e)

    # Supprimer l'agent lui-même
    db.delete(agent)
    db.commit()

    return {"message": "Agent et données associées supprimés avec succès"}


# On définit le nom du header que l'utilisateur devra envoyer
api_key_header = APIKeyHeader(name="X-Agent-Key", auto_error=True)

@router.post("/execute/{agent_id}")
async def execute_private_agent(
    agent_id: int,
    payload: Dict[str, Any],
    api_key: str = Security(api_key_header),
    db: Session = Depends(get_db)
):
    """Point d'entrée public pour exécuter un agent publié via clé API."""
    # 1. Vérifier si l'agent existe, est publié et si la clé correspond
    agent = db.exec(
        select(Agent).where(
            Agent.id == agent_id,
            Agent.is_published == True,
            Agent.api_key == api_key
        )
    ).first()

    if not agent:
        raise HTTPException(
            status_code=403,
            detail="Accès interdit : Agent non publié ou clé API invalide"
        )

    # 2. Extraire nodes/edges depuis graph_data (stocké en JSON string)
    try:
        graph_data = json.loads(agent.graph_data or "{}")
        nodes_raw = graph_data.get("nodes", [])
        edges_raw = graph_data.get("edges", [])
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Configuration de l'agent corrompue")

    # Convertir les dicts bruts en objets Pydantic que LangGraphBuilder attend
    from app.schemas.workflow import Node, Edge
    try:
        nodes = [Node.model_validate(n) for n in nodes_raw]
        edges = [Edge.model_validate(e) for e in edges_raw]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de structure de l'agent : {str(e)}")

    # 3. Construction dynamique du graphe
    builder = LangGraphBuilder(nodes=nodes, edges=edges)
    graph = builder.build()

    # 4. Exécution avec monitoring
    start_time = time.time()
    status = "success"
    error_msg = None
    tokens_used = 0
    router_decision = "general"
    
    # Extraire ou générer un thread_id
    thread_id = payload.get("thread_id", f"api_{agent.id}_{int(time.time())}")
    user_message = payload.get("message", "")

    try:
        # Sauvegarder le message utilisateur
        save_message(thread_id=thread_id, role="user", content=user_message, user_id=agent.user_id, agent_id=agent.id)

        inputs = {
            "input": user_message,
            "history": payload.get("history", []),
            "documents": [],
            "context": "",
            "output": "",
            "logs": [],
            "intermediate_results": {}
        }
        result = graph.invoke(inputs)
        
        intermediate = result.get("intermediate_results", {})
        tokens_used = intermediate.get("tokens_used", 0)
        router_decision = intermediate.get("router_decision", "general")
        
        output = result.get("output")

        # Sauvegarder la réponse assistant
        save_message(thread_id=thread_id, role="assistant", content=output, user_id=agent.user_id, agent_id=agent.id)

        return {
            "agent_id": agent.id,
            "thread_id": thread_id,
            "output": output,
            "status": "success"
        }
    except Exception as e:
        status = "error"
        error_msg = str(e)
        logger.error(f"Erreur d'exécution agent privé : {error_msg}")
        raise HTTPException(status_code=500, detail="Erreur interne de l'agent")
    finally:
        # Enregistrer l'exécution dans les stats
        duration = time.time() - start_time
        with Session(engine) as session:
            execution_log = AgentExecution(
                agent_id=agent.id,
                status=status,
                duration=duration,
                error_message=error_msg,
                tokens_used=tokens_used,
                router_decision=router_decision
            )
            session.add(execution_log)
            session.commit()

@router.get("/monitoring/stats")
async def get_monitoring_stats(agent_id: Optional[int] = None, db: Session = Depends(get_db)):
    """Récupère les statistiques globales pour le dashboard de monitoring."""
    
    # Construction de la requête de base
    base_query = select(AgentExecution.id)
    if agent_id is not None:
        base_query = base_query.where(AgentExecution.agent_id == agent_id)
        
    duration_query = select(AgentExecution.duration)
    if agent_id is not None:
        duration_query = duration_query.where(AgentExecution.agent_id == agent_id)

    # 1. Total des exécutions
    total = db.exec(select(func.count()).select_from(base_query.subquery())).one()
    
    # 2. Taux de succès
    success_query = base_query.where(AgentExecution.status == "success")
    success_count = db.exec(select(func.count()).select_from(success_query.subquery())).one()
    success_rate = (success_count / total * 100) if total > 0 else 0
    
    # 3. Temps de réponse moyen
    avg_duration = db.exec(select(func.avg(duration_query.subquery().c.duration))).one() or 0
    
    # 4. Nombre d'agents actifs (ayant au moins une exécution)
    if agent_id is not None:
        active_agents = 1 if total > 0 else 0
    else:
        active_agents = db.exec(select(func.count(AgentExecution.agent_id.distinct()))).one()
    # 5. Total Tokens
    token_query = select(func.sum(AgentExecution.tokens_used))
    if agent_id is not None:
        token_query = token_query.where(AgentExecution.agent_id == agent_id)
    total_tokens = db.exec(token_query).one() or 0

    # 6. Intent Distribution
    intent_query = select(AgentExecution.router_decision, func.count()).group_by(AgentExecution.router_decision)
    if agent_id is not None:
        intent_query = intent_query.where(AgentExecution.agent_id == agent_id)
    intent_counts = db.exec(intent_query).all()
    
    intentDistribution = [{"intent": row[0] or "general", "count": row[1]} for row in intent_counts]
    
    return {
        "totalExecutions": total,
        "successRate": round(success_rate, 2),
        "avgResponseTime": int(avg_duration * 1000), # conversion en ms
        "activeAgents": active_agents,
        "errorRate": round(100 - success_rate, 2),
        "totalTokens": total_tokens or 0,
        "intentDistribution": intentDistribution
    }

@router.get("/monitoring/activity")
async def get_monitoring_activity(agent_id: Optional[int] = None, limit: int = 15, db: Session = Depends(get_db)):
    """Récupère les exécutions les plus récentes."""
    query = select(AgentExecution, Agent.name).join(Agent)
    
    if agent_id is not None:
        query = query.where(AgentExecution.agent_id == agent_id)
        
    activities = db.exec(
        query.order_by(AgentExecution.created_at.desc()).limit(limit)
    ).all()
    
    formatted = []
    for exec_log, agent_name in activities:
        # Calcul du temps écoulé simplifié
        now = datetime.utcnow()
        diff = now - exec_log.created_at
        if diff.seconds < 60: time_str = f"{diff.seconds}s ago"
        elif diff.seconds < 3600: time_str = f"{diff.seconds // 60}m ago"
        else: time_str = f"{diff.seconds // 3600}h ago"

        formatted.append({
            "id": exec_log.id,
            "type": "success" if exec_log.status == "success" else "error",
            "agent": f"{agent_name} #{exec_log.agent_id}",
            "action": "Workflow executed" if exec_log.status == "success" else "Execution failed",
            "time": time_str,
            "duration": f"{exec_log.duration:.2f}s"
        })
    
    return formatted