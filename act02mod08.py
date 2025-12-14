# Imagina que eres parte de un equipo de desarrollo de un sistema de reconocimiento de imágenes
# para una aplicación móvil. La aplicación debe identificar y clasificar imágenes de distintos tipos de
# frutas. Tu equipo ha decidido utilizar Deep Learning para resolver este problema, y ahora tienes que
# tomar decisiones importantes sobre la arquitectura de la red neuronal y los frameworks a utilizar.

# 1. Arquitectura de Red Neuronal (2.5 puntos)
# El equipo está considerando usar una red neuronal convolucional (CNN) para la tarea de clasificación
# de imágenes. Responde las siguientes preguntas:
# • ¿Qué es una red neuronal convolucional (CNN) y por qué es adecuada para tareas de visión por 
# computadora, como la clasificación de imágenes?

# red neuronal convolucional (CNN) es un tipo de red neuronal profunda especialmente diseñada para 
# procesar datos visuales, como imágenes. Su diseño le permite extraer automáticamente las 
# características relevantes de una imagen, como bordes o texturas, sin necesidad de que un humano las 
# preprocese o etiquete manualmente. Esta capacidad de extracción automática de características hace 
# que las CNN sean la arquitectura más adecuada para tareas de visión por computadora, como la 
# clasificación de imágenes, el reconocimiento de objetos o el diagnóstico médico a través de imágenes.

# • ¿Cuáles son las principales capas que forman una CNN y qué función cumple cada una de ellas?
# Una CNN se compone principalmente de tres tipos de capas:
# Capas Convolucionales: En estas capas se aplican filtros (kernels) a la imagen de entrada para 
# detectar y extraer características locales como bordes, esquinas o texturas. Cada filtro genera un 
# mapa de características que resalta la presencia de un patrón específico en la imagen.
# Capas de Pooling: Después de una capa convolucional, se utilizan capas de pooling para reducir la 
# dimensionalidad de los mapas de características. Esto no solo disminuye la cantidad de cálculos, 
# sino que también ayuda a que el modelo sea más robusto a las variaciones de posición de los objetos 
# en la imagen. El tipo de pooling más común es el max pooling, que selecciona el valor más alto de un 
# área específica del mapa de características.
# Capas Completamente Conectadas: Estas capas se encuentran al final de la red. Su función es tomar las 
# características extraídas por las capas convolucionales y de pooling, y utilizarlas para realizar la 
# clasificación final de la imagen.

# 2. Frameworks para Deep Learning (2.5 puntos)
# El equipo tiene que decidir entre usar TensorFlow, Keras o PyTorch para implementar la red neuronal.
# Responde las siguientes preguntas:
# • ¿Cuáles son las principales diferencias entre TensorFlow, Keras y PyTorch? ¿Qué ventajas tiene 
# cada uno para un proyecto de clasificación de imágenes?

# TensorFlow    Creado por Google. Es muy escalable, ideal para manejar grandes volúmenes de datos y 
#               para entrenar modelos complejos en diversos dispositivos. Su API principal es para 
#               Python, pero tiene interfaces para otros lenguajes. Ofrece un ecosistema completo para 
#               la implementación en producción, con herramientas como TensorBoard, TensorFlow Serving, 
#               TensorFlow Lite y TensorFlow.js.
# Keras         Es una API de alto nivel para crear y entrenar redes neuronales. Es conocido por su 
#               facilidad de uso y rapidez para el prototipado. Originalmente era un framework 
#               independiente, pero ahora está integrado en TensorFlow. Su modularidad permite diseñar 
#               modelos de manera intuitiva, y es ideal para principiantes.
# PyTorch       Desarrollado por Facebook. Utiliza un grafo computacional dinámico, lo que lo hace muy 
#               flexible y fácil de depurar. Es muy popular en la comunidad de investigación académica 
#               debido a su flexibilidad y a su buena integración con otras bibliotecas de Python 
#               como NumPy.

# TensorFlow: Su principal ventaja es su escalabilidad y ecosistema completo. Sería una excelente opción
# para un proyecto que podría escalar para clasificar una cantidad masiva de imágenes de frutas o para 
# ser implementado en una aplicación móvil, gracias a TensorFlow Lite.
# Keras: Su gran ventaja es la facilidad de uso y la rapidez para el prototipado. Para un proyecto 
# inicial de clasificación de imágenes de frutas, Keras permite construir, probar y modificar modelos 
# de manera muy ágil, lo cual es ideal para un equipo que necesita resultados rápidos.
# PyTorch: Su principal ventaja es su flexibilidad y el uso de un grafo computacional dinámico. Es ideal
# si el equipo de desarrollo necesita experimentar con diferentes arquitecturas o si la tarea requiere 
# de una alta personalización del modelo.

# • Si fueras tú quien tiene que tomar la decisión, ¿qué framework elegirías para este proyecto y 
# por qué?

# Para este proyecto de clasificación de imágenes de frutas, elegiría Keras debido a su facilidad de uso
# y rapidez de prototipado. Keras está diseñado para ser una API de alto nivel que simplifica la 
# creación de redes neuronales, lo cual es perfecto para un proyecto con un objetivo claro como este. 
# Permite construir y probar modelos de manera rápida y eficiente sin la complejidad de otros 
# frameworks. Además, al estar integrado con TensorFlow, puede aprovechar su potencia y escalabilidad 
# si el proyecto crece en el futuro.

# 3. Proceso de Entrenamiento (2.5 puntos)
# El equipo ha recolectado un conjunto de datos de imágenes de frutas para entrenar la red neuronal.
# Responde las siguientes preguntas:
# • ¿Cómo organizarías el conjunto de datos para entrenar un modelo de clasificación de imágenes?

# Organizaría el conjunto de datos en tres subconjuntos principales:
# Conjunto de Entrenamiento: Contendría la mayoría de las imágenes (por ejemplo, 75% del total). 
# Este conjunto se usa para entrenar el modelo, ajustando sus pesos y sesgos para que aprenda a 
# reconocer los patrones de cada tipo de fruta.
# Conjunto de Validación: Aproximadamente el 15% de las imágenes se usarían para este conjunto. 
# Se utiliza durante el entrenamiento para evaluar el rendimiento del modelo en datos que no ha visto 
# antes. Esto ayuda a ajustar los hiperparámetros y a evitar el sobreajuste (overfitting).
# Conjunto de Prueba: El 10% restante se usaría para este conjunto. Se utiliza solo una vez, 
# al final del entrenamiento, para evaluar el rendimiento final del modelo en datos completamente 
# nuevos. Esto da una medida objetiva de la capacidad de generalización del modelo.

# • ¿Qué pasos seguirías para entrenar y evaluar el modelo? Menciona al menos tres métricas que 
# utilizarías para evaluar el rendimiento de la red neuronal.

# 1. Preprocesamiento de datos: Antes de entrenar, las imágenes deben ser preprocesadas. Esto incluye 
# redimensionar todas las imágenes a un tamaño uniforme y normalizar los valores de los píxeles 
# (por ejemplo, escalándolos de 0-255 a 0-1).
# 2. Aumento de datos (Data Augmentation): Para aumentar la cantidad de datos y hacer el modelo más 
# robusto, se aplicarían transformaciones aleatorias a las imágenes de entrenamiento (rotaciones, 
# cambios de brillo, etc.).
# 3. Definición de la arquitectura: Se construiría el modelo CNN, definiendo las capas convolucionales,
# de pooling y completamente conectadas.
# 4. Compilación del modelo: Se configuraría el modelo para el entrenamiento, eligiendo una función de 
# pérdida (por ejemplo, entropía cruzada categórica para la clasificación) y un optimizador (como Adam).
# 5. Entrenamiento: Se entrenaría el modelo utilizando el conjunto de entrenamiento y se validaría su 
# desempeño con el conjunto de validación para monitorear el progreso y evitar el sobreajuste.
# 6. Evaluación: Una vez finalizado el entrenamiento, se evaluaría el modelo con el conjunto de prueba 
# utilizando métricas de rendimiento clave.
# Métricas para evaluar el rendimiento:
# Precisión (Accuracy): La proporción de predicciones correctas sobre el total de predicciones. Es la 
# métrica más simple, pero puede ser engañosa si los datos están desbalanceados.
# Matriz de Confusión: Una tabla que muestra el número de predicciones correctas e incorrectas para cada
# clase. Permite ver si el modelo confunde ciertas frutas con otras.
# Precisión y Recall: La precisión mide la proporción de positivos verdaderos sobre el total de 
# positivos predichos. El recall mide la proporción de positivos verdaderos que fueron identificados 
# correctamente. Estas métricas son especialmente útiles para entender el desempeño en cada clase de 
# fruta.

# 4. Casos de Uso de Deep Learning (2.5 puntos)
# Además de la clasificación de imágenes, se considera utilizar Deep Learning en otros contextos, como 
# la traducción automática y el análisis de sentimientos. Responde las siguientes preguntas:
# • ¿Qué otros casos de uso crees que se beneficiarían de utilizar redes neuronales profundas (Deep 
# Learning)? Justifica tu respuesta.

# El Deep Learning es muy beneficioso en tareas que involucran datos complejos y no estructurados, 
# donde las características deben ser aprendidas automáticamente. Algunos otros casos de uso incluyen:
# Traducción automática: Las Redes Neuronales Recurrentes (RNN) y los Transformers son ideales para 
# procesar secuencias de lenguaje, lo que permite traducir texto de un idioma a otro con gran precisión.
# Análisis de sentimientos: Al igual que la traducción, las RNN y los Transformers pueden analizar 
# secuencias de texto para determinar la intención o el sentimiento detrás de un mensaje, como si una 
# reseña de producto es positiva o negativa.
# Reconocimiento de voz: Las RNN son capaces de convertir voz a texto y entender el lenguaje hablado, 
# lo que es esencial para asistentes virtuales y sistemas de dictado.
# Diagnóstico médico: Las CNN pueden analizar imágenes médicas, como radiografías o resonancias 
# magnéticas, para detectar anomalías o enfermedades, ayudando a los médicos a hacer diagnósticos más 
# rápidos y precisos.
# Vehículos autónomos: El Deep Learning permite a los vehículos procesar datos de cámaras y sensores 
# para detectar objetos, peatones, señales de tráfico y tomar decisiones en tiempo real.

# • ¿En qué casos sería más adecuado usar Machine Learning tradicional en lugar de Deep Learning?

# Aunque el Deep Learning es muy poderoso, no siempre es la mejor opción. El Machine Learning tradicional 
# sería más adecuado en los siguientes casos:
# Conjuntos de datos pequeños: Los modelos de Machine Learning tradicional, como el Random Forest o las 
# máquinas de vectores de soporte (SVM), requieren menos datos para entrenarse y funcionar de manera 
# efectiva. El Deep Learning, en cambio, necesita grandes volúmenes de datos para aprender 
# representaciones útiles.
# Datos estructurados: Cuando los datos están bien organizados en tablas con características claras 
# (por ejemplo, datos de clientes, precios de viviendas, etc.), los modelos tradicionales a menudo 
# superan a las redes neuronales profundas y son más rápidos de entrenar.
# Problemas con un menor número de características (features): Si las características de entrada pueden 
# ser extraídas manualmente de manera sencilla, el Machine Learning tradicional puede ser la opción más
# eficiente. El Deep Learning brilla cuando la extracción de características es una tarea compleja en 
# sí misma, como en el caso de las imágenes.
# Necesidad de un modelo interpretable: En algunos campos, como las finanzas o la medicina, es crucial 
# entender por qué un modelo toma una decisión. Los modelos de Machine Learning tradicional son 
# generalmente más interpretables que los modelos de Deep Learning, que a menudo se consideran "cajas 
# negras".