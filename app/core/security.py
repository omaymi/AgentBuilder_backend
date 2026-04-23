from datetime import datetime, timedelta
from passlib.context import CryptContext # un mot de passe ==> en "hash"
from jose import jwt # créer et lire les JSON Web Tokens (les badges d'accès)
import hashlib

# Clé secrète pour signer les tokens (À METTRE DANS TON .env PLUS TARD !)
SECRET_KEY = "HDKBE7"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7 # Le token est valide 7 jours


pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Normalisation (solution propre au problème 72 bytes)
def normalize_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

#  Hash password lors de l'inscription
def get_password_hash(password: str):
    normalized = normalize_password(password)
    return pwd_context.hash(normalized)

# lors du login
def verify_password(plain_password: str, hashed_password: str):
    normalized = normalize_password(plain_password)
    return pwd_context.verify(normalized, hashed_password)

# génère le "ticket" final envoyé au frontend
def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    # Le résultat est une longue chaîne de caractères que le frontend stockera dans le localStorage