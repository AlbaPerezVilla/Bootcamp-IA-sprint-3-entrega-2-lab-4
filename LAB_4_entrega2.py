## Sprint 3 lab 4 entrega 2

import sys
print(sys.executable)


import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import Tool
from langchain.agents import create_react_agent, AgentExecutor


# API Key ficticia
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    api_key="sk-FAKE_KEY_FOR_BOOTCAMP",
    temperature=0
)

## Base de datos simulada utilizando pandas
data = {
    "curso": ["Deep Learning Básico", "Machine Learning", "Python Avanzado", "Inteligencia Artificial"],
    "tema": ["Redes Neuronales", "Regresión", "Funciones y Clases", "Agentes de IA"],
    "lección": ["Introducción a Redes Neuronales", "Regresión Lineal y Polinómica", "Programación Orientada a Objetos", "Creación de Agentes"],
    "ejercicio": ["Ejercicio 1", "Ejercicio 2", "Ejercicio 3", "Ejercicio 4"],
    "nivel_dificultad": ["Básico", "Intermedio", "Avanzado", "Avanzado"]
}

df_cursos = pd.DataFrame(data)
print(df_cursos)

## Definir los agentes

# Agente 1: Prcesador de consultas
def agente_procesador_consulta(pregunta: str):
    prompt = f"""
    El LLM categoriza la siguiente consulta de un usuario sobre cursos online en una de estas categorías:
    - leccion
    - ejercicio
    - bug o soporte técnico

    Consulta: "{pregunta}"
    Devuelve solo la categoría.
    """
    response = llm.invoke(prompt).content.strip().lower()
    return response

# Agente 2: Buscador de contenido 

def agente_buscador_contenido(pregunta : str):
    """ 
    Busca en la base de datos buscando coincidencias del texto
    """
    resultados = df_cursos[df_cursos.apply(lambda row: row.astype(str).str.contains(pregunta, case=False).any(), axis=1)]
    
    if resultados.empty:
        return "No se encontraron resultados relevantes."

    return resultados.iloc[0].to_dict()
# Agente 3: Generador de respuestas

def agente_generador_respuesta(datos):
    if isinstance(datos, str):
        return datos  # No se encontró nada
    else:
        respuesta = f"""La lección recomendada es '{datos['leccion']}', 
        del curso '{datos['curso']}'. 
        Nivel de dificultad: {datos['nivel_dificultad']}.
        Ejercicio relacionado: {datos['ejercicio']}."""
        return respuesta

## Definir el flujo de trabajo (implementar el workflow )

procesador_tool = Tool(
    name="procesar_consulta",
    func=agente_procesador_consulta,
    description="Clasifica una consulta de usuario en leccion, ejercicio o soporte."
)

buscador_tool = Tool(
    name="buscar_contenido",
    func=agente_buscador_contenido,
    description="Busca información relevante en la base de datos de cursos."
)

generador_tool = Tool(
    name="generar_respuesta",
    func=agente_generador_respuesta,
    description="Genera una respuesta final para el usuario basada en información encontrada."
)

tools = [agente_procesador_consulta, agente_buscador_contenido, agente_generador_respuesta]


## Prompt del agente principal
prompt = ChatPromptTemplate.from_template("""
Resuelve la consulta del usuario utilizando las herramientas proporcionadas.

Formato ReAct:
Thought: Explica tu razonamiento.
Action: elige una herramienta
Action Input: el input para la herramienta
Observation: resultado
(Itera hasta que tengas suficiente información)
Final Answer: la respuesta final para el usuario.

Pregunta del usuario:
{input}
""")

## Creación del agente principal 
agente = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

executor = AgentExecutor(agent=agente, tools=tools, verbose=True)


## Realizamos pruebas con consultas ficticias para comprobar que el flujo de trabajo funciona

## Ejemplo práctico

pregunta_usuario = "¿Cuál es la lección más adecuada para aprender sobre redes neuronales?"
respuesta_final = executor.invoke({"input": pregunta_usuario})

print("\n Respuesta final del LLM:  \n")
print(respuesta_final)
