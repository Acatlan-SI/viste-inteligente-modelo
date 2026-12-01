"""
auth.py
-------
Verificación de Firebase ID Token para proteger los endpoints.

Solo el frontend (Streamlit en Cloud Run) debe poder llamar a este servicio.
Se valida el token JWT de Firebase en cada request protegido.
"""

import logging
import os
from functools import lru_cache

import firebase_admin
from firebase_admin import auth, credentials
from fastapi import HTTPException, Request, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

logger = logging.getLogger(__name__)

security = HTTPBearer(auto_error=False)


@lru_cache()
def get_firebase_app():
    """
    Inicializa la app de Firebase Admin SDK.
    Se usa lru_cache para inicializar solo una vez.
    """
    try:
        service_account_path = os.getenv("FIREBASE_SERVICE_ACCOUNT")
        if service_account_path and os.path.exists(service_account_path):
            logger.info(f"Cargando credenciales Firebase desde: {service_account_path}")
            cred = credentials.Certificate(service_account_path)
            firebase_admin.initialize_app(cred)
        else:
            logger.info("Usando Application Default Credentials para Firebase")
            firebase_admin.initialize_app()
        
        return firebase_admin.get_app()
        
    except ValueError:
        return firebase_admin.get_app()
    except Exception as e:
        logger.error(f"Error al inicializar Firebase Admin: {str(e)}")
        raise RuntimeError(f"No se pudo inicializar Firebase Admin: {str(e)}")


async def verify_firebase_token(request: Request, credentials: HTTPAuthorizationCredentials = None):
    """
    Middleware/Dependencia para verificar el ID Token de Firebase.
    """
    if request.url.path == "/health":
        return None
    
    # 1. GARANTIZAR QUE FIREBASE ESTÉ INICIALIZADO ANTES DE USARLO
    get_firebase_app()
    
    environment = os.getenv("ENVIRONMENT", "development")
    is_production = environment.lower() == "production"
    
    # Si no hay token, decidimos qué hacer según el entorno
    if not credentials:
        if is_production:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token de autenticación requerido en producción",
                headers={"WWW-Authenticate": "Bearer"},
            )
        else:
            logger.warning("⚠️ Modo desarrollo: acceso sin autenticación")
            return {"uid": "local_test_user", "email": "test@local.com"}
    
    token = credentials.credentials
    
    try:
        # 2. AQUÍ YA NO FALLARÁ CON "app does not exist"
        decoded_token = auth.verify_id_token(token)
        user_info = {
            "uid": decoded_token.get("uid"),
            "email": decoded_token.get("email"),
            "email_verified": decoded_token.get("email_verified", False),
        }
        logger.info(f"✅ Usuario autenticado: {user_info['uid']}")
        return user_info
        
    except auth.ExpiredIdTokenError:
        raise HTTPException(status_code=401, detail="El token ha expirado")
    except auth.RevokedIdTokenError:
        raise HTTPException(status_code=401, detail="El token ha sido revocado")
    except auth.InvalidIdTokenError:
        raise HTTPException(status_code=401, detail="Token inválido")
    except Exception as e:
        # Si falla la verificación, en producción lanzamos error, en local hacemos fallback
        logger.error(f"Error al verificar token Firebase: {str(e)}")
        if is_production:
            raise HTTPException(status_code=401, detail=f"Error de autenticación: {str(e)}")
        else:
            logger.warning("⚠️ Token inválido en desarrollo, usando mock como fallback")
            return {"uid": "local_test_user", "email": "test@local.com"}


def get_current_user(request: Request, credentials: HTTPAuthorizationCredentials = None):
    """Marcador sin implementación; no se usa en los endpoints actuales."""
    pass