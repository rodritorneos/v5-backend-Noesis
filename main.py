
from typing import List
from sqlalchemy.orm import Session
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from models import Base, Feedback, Oracion, Puntaje, Usuario, Docente
from schemas import (
    UsuarioChangePassword,
    UsuarioUpdateProfile,
    UsuarioInfo,
    LoginResponse,
    UsuarioResponse,
    UsuarioRegistro,
    UsuarioLogin,
    DocenteResponse,
    DocenteRegistro,
    DocenteLogin,
    DocenteInfo,
    OracionBase,
    OracionResponse,
    FeedbackResponse,
    AnalizarPronunciacionRequest,
    AnalizarPronunciacionResponse,
    MessageResponse,
    RegistroResponse,
    EstudianteEstadisticas,
    UsuarioHistorialResponse
)
from database import get_db, engine
import requests
import re
import torch
import soundfile as sf
import numpy as np
import noisereduce as nr
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from difflib import SequenceMatcher
from pydub import AudioSegment
from gtts import gTTS
import os

# Crear las tablas en la base de datos
Base.metadata.create_all(bind=engine)

# Configuración
REF_FILE = "voz_ref.wav"
USER_FILE = "voz_user.wav"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_URL = "http://localhost:11434/v1/chat/completions"
TEMAS = ["Verb to be", "Present Simple", "The verb can", "Future Perfect"]
usadas = set()

# Cargar modelo ASR
processor = Wav2Vec2Processor.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english")
model = Wav2Vec2ForCTC.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english").to(DEVICE)

# Inicializar FastAPI
app = FastAPI()

# Habilitar CORS
origins = ["*"]  # Ajusta según lo que necesites
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # Permitir solicitudes desde los orígenes especificados
    allow_credentials=True,
    allow_methods=["*"],  # Permitir todos los métodos HTTP (GET, POST, etc.)
    allow_headers=["*"],  # Permitir todos los encabezados
)

# === Función para generar oraciones desde Ollama ===
def generar_oracion_tema(tema: str):
    prompt = f"Generate ONE very short and simple English sentence (A1–A2 level) for the topic '{tema}'. Example: 'He is happy.' or 'I can run fast.' Avoid repetition or complex words."
    try:
        response = requests.post(MODEL_URL, json={
            "model": "gemma3:4b-it-qat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.8
        })
        response.raise_for_status()
        data = response.json()
        frase = data["choices"][0]["message"]["content"].strip()

        frase = re.sub(r'[*"`]', '', frase).strip()
        frase = frase[0].upper() + frase[1:]
        if not frase.endswith("."):
            frase += "."
        
        # Asegurarse de que la oración no se repita
        if frase.lower() in usadas:
            return generar_oracion_tema(tema)
        usadas.add(frase.lower())
        return frase

    except requests.RequestException as e:
        print(f"Error al generar oración con Ollama: {e}")
        return "Error en la generación de la oración."

# === Función para generar TTS ===
def generar_tts(frase: str, filename_wav: str):
    temp_mp3 = "voz_temp.mp3"
    tts = gTTS(text=frase, lang="en", slow=False)
    tts.save(temp_mp3)

    sound = AudioSegment.from_file(temp_mp3, format="mp3")
    sound = sound.set_frame_rate(16000).set_channels(1)
    sound.export(filename_wav, format="wav")
    os.remove(temp_mp3)

# === Función para grabar audio ===
def grabar_audio(filename: str, frase: str, fs=16000, base_duracion=6):
    palabras = len(frase.split())
    duracion = base_duracion + (palabras * 0.6)

    grabacion = sd.rec(int(duracion * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()

    # Reducción de ruido y amplificación
    audio = np.squeeze(grabacion)
    audio = nr.reduce_noise(y=audio, sr=fs, prop_decrease=0.2)
    audio = audio * 25.0  # Aumentar sensibilidad
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    sf.write(filename, audio, fs)

# === Función de transcripción ===
def transcribir_audio(filename: str):
    speech, fs = sf.read(filename)
    input_values = processor(speech, return_tensors="pt", sampling_rate=fs).input_values.to(DEVICE)
    logits = model(input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.decode(predicted_ids[0])
    return transcription.lower().strip()

# === Función para comparar pronunciación ===
def comparar_textos(ref: str, user: str):
    return SequenceMatcher(None, ref, user).ratio()

# =========== FUNCIONES USUARIO ========== #

def get_user_by_email(db: Session, email: str):
    return db.query(Usuario).filter(Usuario.email == email).first()

# NUEVA función auxiliar para buscar por username
def get_user_by_username(db: Session, username: str):
    return db.query(Usuario).filter(Usuario.username == username).first()

# Función create_user actualizada
def create_user(db: Session, username: str, email: str, password: str):
    db_user = Usuario(username=username, email=email, password=password)
    db.add(db_user)  # Asegurarse de que el objeto esté agregado a la sesión
    db.commit()  # Hacer commit para guardar los cambios
    db.refresh(db_user)  # Refrescar el objeto para obtener el ID
    return db_user
    
    # Crear puntaje inicial
    db_puntaje = Puntaje(
        usuario_id=db_user.id,
        puntaje_obtenido=0,
        puntaje_total=20,
        nivel="Básico"
    )
    db.add(db_puntaje)
    db.commit()
    
    return db_user    

# =========== FUNCIONES DOCENTE ========== #
# Funciones auxiliares para docentes
def get_teacher_by_email(db: Session, email: str):
    return db.query(Docente).filter(Docente.email == email).first()

def get_teacher_by_username(db: Session, username: str):
    return db.query(Docente).filter(Docente.username == username).first()

def create_teacher(db: Session, username: str, email: str, password: str):
    db_teacher = Docente(username=username, email=email, password=password, institucion="CCJCALLAO")
    db.add(db_teacher)
    db.commit()  # Asegurarse de hacer commit
    db.refresh(db_teacher)  # Refrescar el objeto para obtener el ID
    return db_teacher

# =========== FUNCIONES para obtener información de los estudiantes y obtener su progreso ========== #
# Función para obtener un estudiante por ID
def get_estudiante_by_id(db: Session, user_id: int):
    """Obtener un estudiante por su ID"""
    return db.query(Usuario).filter(Usuario.id == user_id).first()

# Función para obtener el historial de evaluaciones de un estudiante
def get_historial_evaluaciones(db: Session, user_id: int):
    """Obtener el historial de evaluaciones de un estudiante"""
    return db.query(Feedback).filter(Feedback.usuario_id == user_id).all()

# Función para obtener las estadísticas de progreso de un estudiante
def get_estadisticas_progreso(db: Session, user_id: int):
    """Obtener las estadísticas de progreso de un estudiante"""
    evaluaciones = get_historial_evaluaciones(db, user_id)
    if not evaluaciones:
        return {"promedio": 0, "mejor_puntaje": 0, "peor_puntaje": 0}

    puntuaciones = [eval.puntaje for eval in evaluaciones]
    promedio = sum(puntuaciones) / len(puntuaciones)
    mejor_puntaje = max(puntuaciones)
    peor_puntaje = min(puntuaciones)

    return {"promedio": promedio, "mejor_puntaje": mejor_puntaje, "peor_puntaje": peor_puntaje}

# Función para obtener la lista de estudiantes ordenada por puntaje
def get_estudiantes_ordenados(db: Session):
    """Obtener la lista de estudiantes ordenados por puntaje promedio"""
    estudiantes = db.query(Usuario).all()
    estudiantes_ordenados = []

    for estudiante in estudiantes:
        estadisticas = get_estadisticas_progreso(db, estudiante.id)
        estudiantes_ordenados.append({
            "id": estudiante.id,
            "username": estudiante.username,
            "puntaje_promedio": estadisticas["promedio"]
        })

    # Ordenar los estudiantes por puntaje promedio de mayor a menor
    estudiantes_ordenados.sort(key=lambda x: x["puntaje_promedio"], reverse=True)
    return estudiantes_ordenados


# === FastAPI Endpoints ===

@app.get("/generar_oracion/{tema}", response_model=OracionBase)
def obtener_oracion(tema: str):
    if tema not in TEMAS:
        raise HTTPException(status_code=404, detail="Tema no encontrado")
    frase = generar_oracion_tema(tema)
    # Retornar la oración sin guardarla en la base de datos
    return Oracion(tema=tema, frase=frase)  

@app.post("/analizar_pronunciacion/", response_model=AnalizarPronunciacionResponse)
async def analizar_pronunciacion(request: AnalizarPronunciacionRequest):
    frase = request.frase
    generar_tts(frase, REF_FILE)
    grabar_audio(USER_FILE, frase)
    
    transcripcion = transcribir_audio(USER_FILE)
    similitud = comparar_textos(frase.lower(), transcripcion)
    porcentaje = round(similitud * 100, 2)
    feedback = ""

    if porcentaje >= 85:
        feedback = "Excelente pronunciación 🎉"
    elif porcentaje >= 70:
        feedback = "Buena pronunciación, pero puedes mejorar algunas palabras 👍"
    else:
        feedback = "Practica más la pronunciación y ritmo 🗣️"

    return AnalizarPronunciacionResponse(transcripcion=transcripcion, porcentaje=porcentaje, feedback=feedback)

@app.on_event("shutdown")
def limpiar_audios():
    for archivo in [REF_FILE, USER_FILE, "voz_temp.mp3"]:
        if os.path.exists(archivo):
            os.remove(archivo)
        

# === Endpoints de USUARIO ===

@app.get("/usuarios", response_model=List[UsuarioResponse])
async def get_usuarios(db: Session = Depends(get_db)):
    """Obtener todos los usuarios con username incluido"""
    usuarios = db.query(Usuario).all()
    return [{"username": user.username, "email": user.email, "password": user.password} for user in usuarios]

@app.post("/usuarios/registro", response_model=RegistroResponse)
async def registrar_usuario(usuario: UsuarioRegistro, db: Session = Depends(get_db)):
    """Registrar un nuevo usuario"""
    # Verificar si el email ya existe
    if get_user_by_email(db, usuario.email):
        raise HTTPException(status_code=400, detail="El email ya está registrado")
    
    # NUEVA VALIDACIÓN: Verificar si el username ya existe
    if get_user_by_username(db, usuario.username):
        raise HTTPException(status_code=400, detail="El username ya está registrado")
    
    # Crear nuevo usuario con username
    nuevo_usuario = create_user(db, usuario.username, usuario.email, usuario.password)
    
    return {"message": "Usuario registrado exitosamente", "email": usuario.email}

@app.post("/usuarios/login", response_model=LoginResponse)
async def login_usuario(usuario: UsuarioLogin, db: Session = Depends(get_db)):
    """Autenticar usuario"""
    usuario_encontrado = get_user_by_email(db, usuario.email)
    
    if not usuario_encontrado:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")
    
    if usuario_encontrado.password != usuario.password:
        raise HTTPException(status_code=401, detail="Contraseña incorrecta")
    
    return {"message": "Login exitoso", "email": usuario.email}

@app.get("/usuarios/{email}", response_model=UsuarioInfo)
async def obtener_usuario(email: str, db: Session = Depends(get_db)):
    """Obtener información de un usuario específico"""
    usuario = get_user_by_email(db, email)
    
    if not usuario:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")
    
    return {"username": usuario.username, "email": usuario.email}  # ← INCLUIR USERNAME

@app.delete("/usuarios/{email}", response_model=MessageResponse)
async def eliminar_usuario(email: str, db: Session = Depends(get_db)):
    """Eliminar un usuario y todos sus datos relacionados"""
    usuario = get_user_by_email(db, email)
    
    if not usuario:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")
    
    # SQLAlchemy eliminará automáticamente los datos relacionados gracias a cascade="all, delete-orphan"
    db.delete(usuario)
    db.commit()
    
    return {"message": "Usuario, favoritos, visitas y puntajes eliminados exitosamente"}


@app.put("/usuarios/{email}/perfil", response_model=MessageResponse)
async def actualizar_perfil_usuario(
    email: str, 
    perfil_actualizado: UsuarioUpdateProfile, 
    db: Session = Depends(get_db)
):
    """Actualizar perfil de usuario (solo username)"""
    usuario = get_user_by_email(db, email)
    if not usuario:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")
    
    # Verificar si el nuevo username ya existe (si es diferente al actual)
    if perfil_actualizado.username != usuario.username:
        usuario_existente = get_user_by_username(db, perfil_actualizado.username)
        if usuario_existente:
            raise HTTPException(status_code=400, detail="El nuevo username ya está registrado")
    
    # Actualizar solo el username (el email se mantiene igual)
    usuario.username = perfil_actualizado.username
    
    db.commit()
    
    return {"message": "Perfil actualizado exitosamente"}


@app.put("/usuarios/{email}/password", response_model=MessageResponse)
async def cambiar_contraseña_usuario(
    email: str, 
    password_data: UsuarioChangePassword, 
    db: Session = Depends(get_db)
):
    """Cambiar contraseña de usuario"""
    usuario = get_user_by_email(db, email)
    if not usuario:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")
    
    # Actualizar la contraseña
    usuario.password = password_data.new_password
    db.commit()
    
    return {"message": "Contraseña actualizada correctamente"}



# === Endpoints de DOCENTE ===

@app.get("/docentes", response_model=List[DocenteResponse])
async def get_docentes(db: Session = Depends(get_db)):
    """Obtener todos los docentes"""
    docentes = db.query(Docente).all()
    return [{"username": d.username, "email": d.email, "password": d.password, "institucion": d.institucion} for d in docentes]

@app.post("/docentes/registro", response_model=RegistroResponse)
async def registrar_docente(docente: DocenteRegistro, db: Session = Depends(get_db)):
    """Registrar un nuevo docente"""
    # Verificar si el email ya existe
    if get_teacher_by_email(db, docente.email):
        raise HTTPException(status_code=400, detail="El email ya está registrado")
    
    # Verificar si el username ya existe
    if get_teacher_by_username(db, docente.username):
        raise HTTPException(status_code=400, detail="El username ya está registrado")
    
    # Validar dominio de email institucional
    if not docente.email.endswith("@ccjcallao.edu.pe"):
        raise HTTPException(status_code=400, detail="Debe usar un correo institucional @ccjcallao.edu.pe")
    
    # Crear nuevo docente
    nuevo_docente = create_teacher(db, docente.username, docente.email, docente.password)
    
    return {"message": "Docente registrado exitosamente", "email": docente.email}

@app.post("/docentes/login", response_model=LoginResponse)
async def login_docente(docente: DocenteLogin, db: Session = Depends(get_db)):
    """Autenticar docente"""
    docente_encontrado = get_teacher_by_email(db, docente.email)
    
    if not docente_encontrado:
        raise HTTPException(status_code=404, detail="Docente no encontrado")
    
    if docente_encontrado.password != docente.password:
        raise HTTPException(status_code=401, detail="Contraseña incorrecta")
    
    return {"message": "Login exitoso", "email": docente.email}

@app.get("/docentes/{email}", response_model=DocenteInfo)
async def obtener_docente(email: str, db: Session = Depends(get_db)):
    """Obtener información de un docente específico"""
    docente = get_teacher_by_email(db, email)
    
    if not docente:
        raise HTTPException(status_code=404, detail="Docente no encontrado")
    
    return {
        "username": docente.username,
        "email": docente.email,
        "institucion": docente.institucion
    }

    # === Endpoints de DASHBOARD DOCENTE ===

# Endpoint para buscar estudiantes
@app.get("/docentes/{id}/buscar-estudiante", response_model=List[UsuarioResponse])
async def buscar_estudiante(query: str, db: Session = Depends(get_db)):
    """Buscar estudiantes por nombre de usuario o correo electrónico"""
    estudiantes = db.query(Usuario).filter(
        Usuario.username.ilike(f"%{query}%") | Usuario.email.ilike(f"%{query}%")
    ).all()

    return [{"id": estudiante.id, "username": estudiante.username, "email": estudiante.email} for estudiante in estudiantes]

# Endpoint para obtener el detalle del estudiante
@app.get("/docentes/{id}/estudiante/{user_id}/detalles", response_model=UsuarioHistorialResponse)
async def obtener_detalle_estudiante(user_id: int, db: Session = Depends(get_db)):
    """Obtener detalles del estudiante (progreso y estadísticas)"""
    estudiante = get_estudiante_by_id(db, user_id)
    if not estudiante:
        raise HTTPException(status_code=404, detail="Estudiante no encontrado")

    # Obtener historial de evaluaciones y estadísticas de progreso
    historial_evaluaciones = get_historial_evaluaciones(db, user_id)
    estadisticas_progreso = get_estadisticas_progreso(db, user_id)

    return {
        "username": estudiante.username,
        "email": estudiante.email,
        "historial_evaluaciones": [{"frase": eval.frase, "puntaje": eval.puntaje, "feedback": eval.feedback} for eval in historial_evaluaciones],
        "estadisticas_progreso": estadisticas_progreso
    }

# Endpoint para obtener las estadísticas de un estudiante
@app.get("/docentes/{id}/estudiante/{user_id}/estadisticas", response_model=EstudianteEstadisticas)
async def obtener_estadisticas_progreso(user_id: int, db: Session = Depends(get_db)):
    """Obtener estadísticas de progreso de un estudiante"""
    estudiante = get_estudiante_by_id(db, user_id)
    if not estudiante:
        raise HTTPException(status_code=404, detail="Estudiante no encontrado")

    estadisticas = get_estadisticas_progreso(db, user_id)
    return estadisticas

# Endpoint para obtener los estudiantes ordenados por puntaje
@app.get("/docentes/{id}/estudiantes")
async def obtener_estudiantes_ordenados(db: Session = Depends(get_db)):
    """Obtener todos los estudiantes ordenados por puntaje promedio"""
    estudiantes_ordenados = get_estudiantes_ordenados(db)
    return estudiantes_ordenados

# Endpoint para obtener el Top 5 estudiantes
@app.get("/docentes/{id}/top-5-estudiantes", response_model=List[UsuarioResponse])
async def obtener_top_5_estudiantes(db: Session = Depends(get_db)):
    """Obtener los 5 mejores estudiantes por puntaje promedio"""
    estudiantes_ordenados = get_estudiantes_ordenados(db)
    return estudiantes_ordenados[:5]