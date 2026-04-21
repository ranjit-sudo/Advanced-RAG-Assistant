from __future__ import annotations

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover - handled at runtime in dependencies
    GraphDatabase = None

from app.core.config import Settings
from app.domain.interfaces import GraphRepository
from app.domain.models import GraphEntity, GraphFact


class Neo4jGraphRepository(GraphRepository):
    def __init__(self, settings: Settings) -> None:
        if GraphDatabase is None:
            raise RuntimeError("neo4j driver is not installed")
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
        )
        self._database = settings.neo4j_database

    def upsert_chunk_entities(self, document_id: str, chunk_id: str, entities: list[GraphEntity]) -> None:
        if not entities:
            return
        with self._driver.session(database=self._database) as session:
            session.run(
                """
                MERGE (d:Document {document_id: $document_id})
                MERGE (c:Chunk {chunk_id: $chunk_id})
                MERGE (d)-[:HAS_CHUNK]->(c)
                """,
                document_id=document_id,
                chunk_id=chunk_id,
            )

            for entity in entities:
                session.run(
                    """
                    MERGE (e:Entity {name: $name})
                    SET e.entity_type = $entity_type
                    MERGE (c:Chunk {chunk_id: $chunk_id})
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    name=entity.name,
                    entity_type=entity.entity_type,
                    chunk_id=chunk_id,
                )

            for idx in range(len(entities) - 1):
                source = entities[idx].name
                target = entities[idx + 1].name
                if source == target:
                    continue
                session.run(
                    """
                    MATCH (a:Entity {name: $source}), (b:Entity {name: $target})
                    MERGE (a)-[r:RELATED_TO]->(b)
                    ON CREATE SET r.weight = 1
                    ON MATCH SET r.weight = r.weight + 1
                    """,
                    source=source,
                    target=target,
                )

    def get_related_facts(self, entities: list[str], limit: int = 10) -> list[GraphFact]:
        if not entities:
            return []
        with self._driver.session(database=self._database) as session:
            result = session.run(
                """
                UNWIND $entities AS entityName
                MATCH (e:Entity {name: entityName})-[r:RELATED_TO]-(n:Entity)
                RETURN e.name AS source_entity, type(r) AS relation, n.name AS target_entity, coalesce(r.weight, 1) AS weight
                ORDER BY weight DESC
                LIMIT $limit
                """,
                entities=entities,
                limit=limit,
            )
            return [
                GraphFact(
                    source_entity=record["source_entity"],
                    relation=record["relation"],
                    target_entity=record["target_entity"],
                    weight=float(record["weight"]),
                )
                for record in result
            ]

    def delete_document_entities(self, document_id: str) -> None:
        with self._driver.session(database=self._database) as session:
            session.run(
                """
                MATCH (d:Document {document_id: $document_id})-[:HAS_CHUNK]->(c:Chunk)
                OPTIONAL MATCH (c)-[m:MENTIONS]->(e:Entity)
                DELETE m
                DETACH DELETE c
                DETACH DELETE d
                """,
                document_id=document_id,
            )

    def close(self) -> None:
        self._driver.close()
