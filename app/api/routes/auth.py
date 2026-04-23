from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlmodel import Session, select
from app.db.database import engine, User # Assure-toi que les imports correspondent à ton projet
from app.core.security import get_password_hash, verify_password, create_access_token
from app.schemas.workflow import UserCreate, Token

router = APIRouter(prefix="/auth", tags=["Authentication"])

#la session se ferme toujours
def get_session():
    with Session(engine) as session:  # garantit que la session est fermée automatiquement à la fin du bloc
        yield session

@router.post("/register", response_model=Token)
async def register(user_data:UserCreate , session: Session=Depends(get_session)):
    # verifier si l'email existe
    statement= select(User).where(User.email==user_data.email)
    existing_user= session.exec(statement).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Cet email est déjà utilisé.")

    hashed_pwd = get_password_hash(user_data.password)
    new_user = User(email=user_data.email, name=user_data.name, hashed_password=hashed_pwd)
    session.add(new_user)
    session.commit()
    session.refresh(new_user)

    # 3. Générer le token de connexion automatique après inscription
    access_token= create_access_token(data={"sub": str(new_user.id)})
    return {"access_token":access_token, "token_type":"bearer", "name": new_user.name}

@router.post("/login", response_model=Token)    
async def login(form_data: OAuth2PasswordRequestForm=Depends(), session: Session=Depends(get_session)):
    statement= select(User).where(User.email==form_data.username)
    user=session.exec(statement).first()

    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email ou mot de passe incorrect",
            headers={"WWW-Authenticate": "Bearer"},)

    access_token= create_access_token(data={"sub": str(user.id)})
    return {"access_token":access_token, "token_type":"bearer", "name": user.name}