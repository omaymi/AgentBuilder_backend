from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any, Annotated, Literal
from app.services.qdrant_service import qdrant_service
from app.services.llm_service import llm_service
from app.schemas.workflow import Node, Edge, ExecutionLog
import logging
import operator
import json
from app.services.web_search import websearch_service

logger = logging.getLogger(__name__)

# 1. Fonction de décision (en dehors de la classe pour être accessible par LangGraph)
def route_question(state: Dict) -> Literal["search", "web", "general"]:
    """Décide du chemin : Recherche Locale, Recherche Web ou Direct LLM"""
    decision = state.get("intermediate_results", {}).get("router_decision", "general")
    if decision == "search":
        return "search"
    elif decision == "web":
        return "web"
    return "general"
    
# l'objet qui circule de nœud en nœud
class AgentState(TypedDict):
    input: str
    history: List[Dict[str, str]]
    documents: List[Dict[str, Any]]
    context: str
    output: str
    logs: Annotated[List[ExecutionLog], operator.add]
    intermediate_results: Dict[str, Any]

class LangGraphBuilder:
    def __init__(self, nodes: List[Node], edges: List[Edge], collection: str = "e5"):
        self.nodes = nodes
        self.edges = edges
        self.collection = collection
        self.workflow = StateGraph(AgentState)
        self.search_id = "non_trouve" 
        self.llm_id = "non_trouve"
        
    def router_node(self, state: AgentState) -> AgentState:
        logger.info("--- ROUTING ---")
        try:
            options = []
            if self.search_id != "non_trouve":
                options.append("- 'search' : Si la question nécessite des documents techniques ou internes.")
            if self.web_search_id != "non_trouve":
                options.append("- 'web' : Si la question porte sur une actualité ou nécessite une recherche internet.")
        
            options.append("- 'general' : Si l'utilisateur salue (Bonjour), remercie, ou pose une question de culture générale simple.")

            options_text = "\n".join(options)

            system_prompt = f"""Tu es un aiguilleur intelligent. Analyse l'entrée utilisateur et choisis la meilleure étape.
            Réponds UNIQUEMENT en JSON : {{"next_step": "search" | "web" | "general"}}.

            Options disponibles :
            {options_text}

            Règle CRITIQUE : Si l'entrée est une politesse (Hello, Merci, etc.) ou une demande triviale, choisis TOUJOURS 'general'."""

            result = llm_service.generate_json(state["input"], "RouteQuery", system_prompt=system_prompt)
            decision = result.get("next_step", "general")
        
        # Sécurité : vérifier que l'option choisie existe
            if decision == "search" and self.search_id == "non_trouve": decision = "general"
            if decision == "web" and self.web_search_id == "non_trouve": decision = "general"

            log = ExecutionLog(
                node_id="router",
                node_type="router",
                status="success",
                message=f"Direction : {decision}",
                data={"decision": decision}
            )
        
            # ✅ On retourne UNIQUEMENT les clés modifiées (pas **state)
            return {
                "intermediate_results": {"router_decision": decision},
                "logs": [log]
            }
        except Exception as e:
            logger.error(f"Erreur Router: {e}")
            return {"intermediate_results": {"router_decision": "general"}}

    def build(self) -> StateGraph:
        # 1. Identification
        self.search_id = "non_trouve"
        self.llm_id = "non_trouve"
        self.web_search_id = "non_trouve"
    
        for n in self.nodes:
            if n.data.type == "vectorSearch": self.search_id = n.id
            elif n.data.type == "webSearch": self.web_search_id = n.id    
            elif n.data.type == "llm": self.llm_id = n.id

        # 2. Ajout des nœuds
        for node in self.nodes:
            self.workflow.add_node(node.id, self._create_node_function(node))

        # 3. Logique de routage évoluée
        # On active le routeur si on a au moins UN outil de recherche
        has_tools = (self.search_id != "non_trouve" or self.web_search_id != "non_trouve")
    
        router_active = has_tools and self.llm_id != "non_trouve"

        if router_active:
            self.workflow.add_node("router", self.router_node)
            self.workflow.set_entry_point("router")
        
            mapping = {
                "search": self.search_id if self.search_id != "non_trouve" else self.llm_id,
                "web": self.web_search_id if self.web_search_id != "non_trouve" else self.llm_id,
                "general": self.llm_id
            }

            self.workflow.add_conditional_edges("router", route_question, mapping)

            # ✅ Quand le router est actif, on ajoute UNIQUEMENT les arêtes
            # entre les outils de recherche et le LLM (search→llm, web→llm)
            # Les arêtes du canvas sont ignorées pour éviter les chemins parallèles invalides
            if self.search_id != "non_trouve":
                self.workflow.add_edge(self.search_id, self.llm_id)
            if self.web_search_id != "non_trouve":
                self.workflow.add_edge(self.web_search_id, self.llm_id)
            # Le LLM se termine
            self.workflow.add_edge(self.llm_id, END)

        else:
            # Simple flux linéaire : on utilise les arêtes du frontend
            entry_node = self._find_entry_node()
            self.workflow.set_entry_point(entry_node.id)

            # 4. Arêtes du frontend (uniquement en mode linéaire)
            for edge in self.edges:
                self.workflow.add_edge(edge.source, edge.target)

            # 5. Clôture vers END
            all_sources = {edge.source for edge in self.edges}
            for node in self.nodes:
                if node.id not in all_sources:
                    try:
                        self.workflow.add_edge(node.id, END)
                    except: pass
                 
        return self.workflow.compile()
        
    def _find_entry_node(self) -> Node:
        """Trouve le node d'entrée (celui qui n'a pas de source)"""
        target_ids = {edge.target for edge in self.edges}
        
        for node in self.nodes:
            if node.id not in target_ids:
                return node
        
        # Si tous les nodes sont des targets, prendre le premier
        return self.nodes[0]
    
    def _create_node_function(self, node: Node):
        """Crée la fonction exécutable pour un node"""
        node_type = node.data.type
        config = node.data.config
        
        if node_type == "vectorSearch":
            return self._create_vector_search_function(node.id, config)
        elif node_type == "llm":
            return self._create_llm_function(node.id, config)
        elif node_type == "webSearch":
            return self._create_web_search_function(node.id, config)
        elif node_type == "conditional":
            return self._create_conditional_function(node.id, config)
        elif node_type == "tool":
            return self._create_tool_function(node.id, config)
        elif node_type == "humanInput":
            return self._create_human_input_function(node.id, config)
        else:
            # Node par défaut (pass-through)
            return self._create_passthrough_function(node.id)
    
    def _create_vector_search_function(self, node_id: str, config: Dict[str, Any]):
        """Crée une fonction de recherche vectorielle"""
        def vector_search_node(state: AgentState) -> AgentState:
            try:
                collection = config.get("collection", self.collection)
                top_k = config.get("topK", 5)
                score_threshold = config.get("scoreThreshold", 0.7)
                
                # Extraire les filtres si présents
                filters = None
                if "filter" in config and config["filter"]:
                    try:
                        filters = json.loads(config["filter"]) if isinstance(config["filter"], str) else config["filter"]
                    except:
                        pass
                
                # Effectuer la recherche
                query = state["input"]
                documents = qdrant_service.search(
                    query=query,
                    collection_name=collection,
                    top_k=top_k,
                    score_threshold=score_threshold,
                    filters=filters
                )
                
                # Log
                log = ExecutionLog(
                    node_id=node_id,
                    node_type="vectorSearch",
                    status="success",
                    message=f"Trouvé {len(documents)} documents dans '{collection}'",
                    data={"num_documents": len(documents), "collection": collection}
                )
                
                # ✅ On retourne UNIQUEMENT les clés modifiées
                return {
                    "documents": documents,
                    "logs": [log]
                }
                
            except Exception as e:
                logger.error(f"Erreur dans vector_search_node : {str(e)}")
                log = ExecutionLog(
                    node_id=node_id,
                    node_type="vectorSearch",
                    status="error",
                    message=f"Erreur : {str(e)}"
                )
                return {"logs": [log]}
        
        return vector_search_node
    
    def _create_llm_function(self, node_id: str, config: Dict[str, Any]):
        """Crée une fonction d'appel LLM"""
        def llm_node(state: AgentState) -> AgentState:
            try:
                temperature = config.get("temperature", 0.7)
                max_tokens = config.get("maxTokens", 1000)
                system_prompt = config.get("systemPrompt", "")
                
                # Utiliser les documents si disponibles (RAG)
                if state.get("documents"):
                    llm_result = llm_service.generate_with_context(
                        query=state["input"],
                        context_documents=state["documents"],
                        system_prompt=system_prompt if system_prompt else None,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        history=state.get("history", [])
                    )
                else:
                    # Appel LLM simple sans contexte
                    llm_result = llm_service.generate(
                        prompt=state["input"],
                        system_prompt=system_prompt if system_prompt else None,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        history=state.get("history", [])
                    )
                 
                response_content = llm_result["content"]
                tokens_used = llm_result["tokens"]
                
                intermediate_results = state.get("intermediate_results", {})
                intermediate_results["tokens_used"] = intermediate_results.get("tokens_used", 0) + tokens_used
                
                log = ExecutionLog( 
                    node_id=node_id,
                    node_type="llm",
                    status="success",
                    message=f"Réponse générée ({len(response_content)} caractères, {tokens_used} tokens)",
                    data={"response_length": len(response_content), "tokens_used": tokens_used}
                )
                
                # ✅ On retourne UNIQUEMENT les clés modifiées
                return {
                    "output": response_content,
                    "intermediate_results": intermediate_results,
                    "logs": [log]
                }
                
            except Exception as e:
                logger.error(f"Erreur dans llm_node : {str(e)}")
                log = ExecutionLog(
                    node_id=node_id,
                    node_type="llm",
                    status="error",
                    message=f"Erreur : {str(e)}"
                )
                return {"logs": [log]}
        
        return llm_node
    
    def _create_web_search_function(self, node_id: str, config: Dict[str, Any]):
        """Crée une fonction de recherche web"""
        def web_search_node(state: AgentState) -> AgentState:
            try:
                
                query = state["input"]
                max_results = config.get("maxResults", 5)
                
                # Exécuter la recherche web
                search_results_text = websearch_service.run(query=query, max_results=max_results)
                
                # Créer un document compatible avec le llm_service
                document = {
                    "content": search_results_text,
                    "score": 1.0,  # Score fictif pour la recherche web
                    "metadata": {"source": "web_search", "query": query}
                }
                
                # Ajouter au contexte (documents) sans muter directement la liste originale
                documents = state.get("documents", [])
                if documents is None:
                    documents = []
                new_documents = list(documents)
                new_documents.append(document)
                
                # Log
                log = ExecutionLog(
                    node_id=node_id,
                    node_type="webSearch",
                    status="success",
                    message=f"Recherche web effectuée pour : '{query}'",
                    data={"query": query, "found": bool(search_results_text and not search_results_text.startswith("Erreur") and not search_results_text.startswith("Aucun"))}
                )
                
                # ✅ On retourne UNIQUEMENT les clés modifiées
                return {
                    "documents": new_documents,
                    "logs": [log]
                }
                
            except Exception as e:
                logger.error(f"Erreur dans web_search_node : {str(e)}")
                log = ExecutionLog(
                    node_id=node_id,
                    node_type="webSearch",
                    status="error",
                    message=f"Erreur : {str(e)}"
                )
                return {"logs": [log]}
        
        return web_search_node
    
    def _create_conditional_function(self, node_id: str, config: Dict[str, Any]):
        """Crée une fonction conditionnelle"""
        def conditional_node(state: AgentState) -> AgentState:
            # Logique conditionnelle simple (à enrichir selon besoins)
            log = ExecutionLog(
                node_id=node_id,
                node_type="conditional",
                status="success",
                message="Condition évaluée"
            )
            return {**state, "logs": [log]}
        
        return conditional_node
    
    def _create_tool_function(self, node_id: str, config: Dict[str, Any]):
        """Crée une fonction d'appel d'outil"""
        def tool_node(state: AgentState) -> AgentState:
            tool_name = config.get("toolName", "unknown")
            log = ExecutionLog(
                node_id=node_id,
                node_type="tool",
                status="success",
                message=f"Outil '{tool_name}' exécuté (mock)"
            )
            return {**state, "logs": [log]}
        
        return tool_node
    
    def _create_human_input_function(self, node_id: str, config: Dict[str, Any]):
        """Crée une fonction pour intervention humaine"""
        def human_input_node(state: AgentState) -> AgentState:
            prompt = config.get("prompt", "Intervention requise")
            log = ExecutionLog(
                node_id=node_id,
                node_type="humanInput",
                status="success",
                message=f"Attente intervention : {prompt}"
            )
            return {**state, "logs": [log]}
        
        return human_input_node
    
    def _create_passthrough_function(self, node_id: str):
        """Crée une fonction pass-through par défaut"""
        def passthrough_node(state: AgentState) -> AgentState:
            log = ExecutionLog(
                node_id=node_id,
                node_type="passthrough",
                status="success",
                message="Node passthrough"
            )
            return {**state, "logs": [log]}
        
        return passthrough_node
