from pydantic import BaseModel, EmailStr
from typing import List

# === Modelo de Login Respuesta (Para Docentes y Usuarios) ===
class LoginResponse(BaseModel):
    message: str
    email: EmailStr

    class Config:
        orm_mode = True

# === Modelos de Usuario ===
class UsuarioResponse(BaseModel):
    username: str
    email: EmailStr
    password: str

    class Config:
        orm_mode = True

class UsuarioRegistro(BaseModel):
    username: str
    email: EmailStr
    password: str

class UsuarioLogin(BaseModel):
    email: EmailStr
    password: str

class UsuarioUpdateProfile(BaseModel):
    username: str

class UsuarioChangePassword(BaseModel):
    new_password: str

class UsuarioInfo(BaseModel):
    username: str
    email: EmailStr

    class Config:
        orm_mode = True

# === Modelos de Docente ===
class DocenteResponse(BaseModel):
    username: str
    email: EmailStr
    password: str
    institucion: str

    class Config:
        orm_mode = True

class DocenteRegistro(BaseModel):
    username: str
    email: EmailStr
    password: str

class DocenteLogin(BaseModel):
    email: EmailStr
    password: str

class DocenteInfo(BaseModel):
    username: str
    email: EmailStr
    institucion: str

    class Config:
        orm_mode = True

# === Otros Modelos ===
class OracionBase(BaseModel):
    tema: str
    frase: str

    class Config:
        orm_mode = True

class OracionResponse(BaseModel):
    tema: str
    frase: str

    class Config:
        orm_mode = True

class FeedbackResponse(BaseModel):
    frase: str
    puntaje: float
    feedback: str

    class Config:
        orm_mode = True

class AnalizarPronunciacionRequest(BaseModel):
    frase: str

class AnalizarPronunciacionResponse(BaseModel):
    transcripcion: str
    porcentaje: float
    feedback: str

class MessageResponse(BaseModel):
    message: str

class RegistroResponse(BaseModel):
    message: str
    email: EmailStr

class EstudianteEstadisticas(BaseModel):
    promedio: float
    mejor_puntaje: float
    peor_puntaje: float

class UsuarioHistorialResponse(BaseModel):
    username: str
    email: EmailStr
    historial_evaluaciones: List[FeedbackResponse]
    estadisticas_progreso: EstudianteEstadisticas

    class Config:
        orm_mode = True