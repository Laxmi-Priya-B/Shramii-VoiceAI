"""MongoDB Atlas client, collections, and index setup."""

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from src.config import get_settings

TRANSCRIPTS_COLLECTION = "transcripts"
EXTRACTED_JSON_COLLECTION = "extracted_json"
DECISION_LOGS_COLLECTION = "decision_logs"

_client: MongoClient | None = None


def get_mongo_client() -> MongoClient:
    """Create or return the singleton PyMongo client."""
    global _client
    if _client is None:
        settings = get_settings()
        if not settings.mongodb_uri:
            raise ValueError("MONGODB_URI environment variable is not set.")
        _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000)
    return _client


def get_mongo_db() -> Database:
    """Return the configured MongoDB database."""
    settings = get_settings()
    return get_mongo_client()[settings.mongodb_db_name]


def get_transcripts_collection(db: Database | None = None) -> Collection:
    return (db if db is not None else get_mongo_db())[TRANSCRIPTS_COLLECTION]


def get_extracted_json_collection(db: Database | None = None) -> Collection:
    return (db if db is not None else get_mongo_db())[EXTRACTED_JSON_COLLECTION]


def get_decision_logs_collection(db: Database | None = None) -> Collection:
    return (db if db is not None else get_mongo_db())[DECISION_LOGS_COLLECTION]


def init_mongo_indexes(db: Database | None = None) -> None:
    """Create indexes for transcripts, extracted JSON, and decision logs."""
    database = db if db is not None else get_mongo_db()

    transcripts = get_transcripts_collection(database)
    transcripts.create_index([("call_sid", ASCENDING)], unique=True)
    transcripts.create_index([("customer_id", ASCENDING), ("created_at", DESCENDING)])
    transcripts.create_index([("visit_id", ASCENDING)])

    extracted = get_extracted_json_collection(database)
    extracted.create_index([("call_sid", ASCENDING)], unique=True)
    extracted.create_index([("intent", ASCENDING), ("created_at", DESCENDING)])
    extracted.create_index([("visit_id", ASCENDING)])

    decisions = get_decision_logs_collection(database)
    decisions.create_index([("run_id", ASCENDING), ("created_at", ASCENDING)])
    decisions.create_index([("visit_id", ASCENDING)])
    decisions.create_index([("decision_type", ASCENDING), ("created_at", DESCENDING)])


def ping_mongo(client: MongoClient | None = None) -> bool:
    """Verify MongoDB Atlas connectivity with a ping command."""
    mongo_client = client or get_mongo_client()
    result = mongo_client.admin.command("ping")
    return result.get("ok") == 1.0
