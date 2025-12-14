# Imagina que eres un científico de datos trabajando para una empresa que quiere predecir la
# probabilidad de que un cliente compre un producto basándose en datos históricos de clientes. La
# empresa tiene varios atributos de los clientes como la edad, ingresos, género, historial de compras,
# etc. Tú decides usar una red neuronal para hacer esta predicción.

# INSTRUCCIONES
# Parte 1: Entendiendo el Problema (2 puntos)
# Pregunta 1:
# En tus propias palabras, ¿qué es una red neuronal artificial y cómo podría ayudarte a resolver el
# problema de predicción de compras de clientes? ¿Por qué elegiste este enfoque?

# Una red neuronal artificial (RNA) es un modelo computacional inspirado en la estructura y el
# funcionamiento del cerebro humano. Está compuesta por neuronas artificiales, organizadas en
# capas, que procesan información mediante conexiones ponderadas. Su objetivo es aprender
# patrones a partir de datos, ajustando los pesos de las conexiones a través de un proceso de
# entrenamiento.

# Para resolver el problema de predicción de compras, una red neuronal podría procesar los datos 
# del cliente (como edad, ingresos, género, etc.) a través de sus capas para identificar relaciones 
# complejas y no lineales entre estos atributos y la probabilidad de que el cliente realice una compra. 
# Elegiría este enfoque porque las redes neuronales son especialmente buenas para la clasificación, 
# que es el tipo de problema en el que se asignan etiquetas a los datos, como en la detección de spam 
# o en el reconocimiento de imágenes. En este caso, la red podría clasificar a un cliente como 
# "propenso a comprar" o "no propenso a comprar".

# Pregunta 2:
# ¿Cuáles son los elementos fundamentales que componen una red neuronal artificial (como el
# perceptrón, capas de entrada, salida y capas ocultas, etc.)? Explica cada uno de ellos de manera
# sencilla.

# Capa de entrada: proceso de recepción de los datos de entrada.
# Capas ocultas: etapa donde se procesa la información mediante funciones de activación.
# Capa de salida: etapa donde se genera la(s) respuesta(s) final(es) del modelo.
# Perceptrón: es una serie de pasos generales que explican el funcionamiento de una red neuronal,
# se considera como la unidad básica de cualquier red neuronal.
# Función de activación: operación matemática que introduce no linealidad en la red.
# Peso: Son indicadores de importancia de cada conexión entre neuronas.
# Sesgos: Es un valor adicional que le ayuda a la red a entender patrones más complejos.

# Parte 2: Arquitectura de la Red Neuronal (2 puntos)
# Pregunta 3:
# Dado que la red neuronal se utilizará para la predicción de compras, ¿qué tipo de arquitectura
# considerarías para este problema? ¿Una red neuronal densa (fully connected)? ¿Por qué?

# La razón para elegir este tipo de arquitectura es que los datos de los clientes (edad, ingresos, 
# historial de compras, etc.) suelen estar en formato tabular, donde cada atributo es independiente 
# del anterior. En una red densa, cada neurona de una capa está conectada a todas las neuronas de la 
# siguiente capa, lo que permite que la red capture todas las posibles interacciones entre los 
# diferentes atributos de los clientes para hacer una predicción. Esta arquitectura es ideal para 
# problemas donde no hay una estructura espacial o temporal específica en los datos, a diferencia de 
# lo que ocurre con imágenes o series de tiempo.

# Pregunta 4:
# ¿Cómo estructurarías la red neuronal para este problema? ¿Qué tamaño tendría la capa de entrada,
# cuántas capas ocultas serían necesarias y qué función de activación utilizarías? Explica las razones
# de tu elección. 

# Estructuraría la red neuronal de la siguiente manera:
# Capa de entrada: El tamaño de esta capa dependería del número de atributos de los clientes que se 
# utilicen como entrada. Si tenemos n atributos (por ejemplo, edad, ingresos, género, etc.), la capa 
# de entrada tendría n neuronas.
# Capas ocultas: Usaría al menos una o dos capas ocultas para permitir que la red aprenda patrones 
# complejos en los datos. La cantidad de neuronas en estas capas se podría determinar a través de 
# experimentación, comenzando con un número de neuronas intermedio entre la capa de entrada y la de 
# salida.
# Función de activación: Usaría la función de activación ReLU (Rectified Linear Unit) en las capas 
# ocultas. ReLU es eficiente computacionalmente y ayuda a evitar problemas de gradiente desvaneciente 
# en redes profundas. En la capa de salida, usaría la función de activación Sigmoide. Esta función es 
# ideal para clasificación binaria porque comprime el resultado entre 0 y 1, lo que se puede 
# interpretar como la probabilidad de que un cliente compre o no el producto.

# Parte 3: Proceso de Entrenamiento (2 puntos)
# Pregunta 5:
# ¿Qué es la función de pérdida (loss function) y por qué es importante en el entrenamiento de la red
# neuronal? En el contexto del caso, ¿qué tipo de función de pérdida crees que sería adecuada?

# La función de pérdida (loss function) es una medida del error entre la salida predicha por la red y 
# el valor real. Es fundamental en el entrenamiento porque proporciona una métrica que la red busca 
# minimizar al ajustar sus pesos y sesgos. En el contexto de la predicción de compras, que es un 
# problema de clasificación binaria (el cliente compra o no), la función de pérdida más adecuada 
# sería la entropía cruzada binaria. Esta función mide la diferencia entre la distribución de 
# probabilidad real (si el cliente compró o no) y la distribución de probabilidad predicha por el 
# modelo, siendo muy efectiva para este tipo de problemas de clasificación

# Pregunta 6:
# Describe el proceso de forward pass y backpropagation. ¿Cómo ayudan estos dos conceptos a 
# mejorar el rendimiento de la red neuronal durante el entrenamiento?

# El forward pass es la fase en la que los datos de entrada se mueven a través de la red, desde la capa 
# de entrada hasta la de salida, para producir una predicción. En este proceso, los datos se multiplican 
# por los pesos, se les suma el sesgo y se les aplica una función de activación en cada capa. El
# backpropagation (retropropagación del error) es el proceso que sigue al forward pass. La red compara 
# su predicción con el valor real y calcula el error. El backpropagation utiliza este error para 
# calcular los gradientes (las derivadas del error respecto a cada peso) y luego ajusta los pesos de 
# las conexiones de la red para reducir el error. Estos dos conceptos son clave para el aprendizaje de 
# la red: el forward pass genera la predicción, y el backpropagation ajusta los pesos para que la 
# próxima predicción sea más precisa. Se repiten en un ciclo continuo hasta que la red alcanza un 
# rendimiento satisfactorio.

# Parte 4: Evaluación y Mejoras (2 puntos)
# Pregunta 7:
# ¿Cómo evaluarías el desempeño de la red neuronal entrenada en este caso de predicción de compras? 
# ¿Qué métricas usarías y por qué?

# Para evaluar el desempeño de la red neuronal en la predicción de compras, usaría métricas de 
# clasificación binaria. Las métricas que usaría serían:
# Precisión (Accuracy): Mide la proporción de predicciones correctas sobre el total de predicciones. 
# Es útil para tener una idea general de qué tan bien funciona el modelo.
# Matriz de confusión: Esta herramienta visual me permitiría ver la cantidad de verdaderos positivos 
# (clientes que compraron y fueron predichos correctamente), verdaderos negativos (clientes que no 
# compraron y fueron predichos correctamente), falsos positivos (clientes que no compraron pero se 
# predijo que sí) y falsos negativos (clientes que compraron pero se predijo que no). Esto es crucial 
# para entender los errores específicos del modelo.
# Precisión (Precision): Mide la proporción de verdaderos positivos entre todas las predicciones 
# positivas. Es útil para saber qué tan confiable es el modelo cuando predice que un cliente va a 
# comprar.
# Recall (Sensibilidad): Mide la proporción de verdaderos positivos entre todos los clientes que 
# realmente compraron. Es importante para asegurarme de que el modelo está identificando a la mayoría 
# de los clientes que sí comprarían.

# Pregunta 8:
# Si el modelo no está funcionando correctamente, ¿qué estrategias implementarías para mejorar su
# desempeño? (Pueden incluir ajustes en la arquitectura, cambio de la función de pérdida, optimización
# de hiperparámetros, etc.).

# Si el modelo no estuviera funcionando correctamente, implementaría las siguientes estrategias:
# Ajustar la arquitectura: Podría modificar el número de capas ocultas o el número de neuronas en cada 
# capa. Aumentar la complejidad podría ayudar al modelo a capturar patrones más difíciles, mientras que 
# simplificar la arquitectura podría evitar el sobreajuste.
# Cambiar la función de activación: Aunque la sigmoide es adecuada para la capa de salida, podría 
# experimentar con diferentes funciones de activación en las capas ocultas, como la tangente 
# hiperbólica (tanh), para ver si mejora el rendimiento.
# Optimizar hiperparámetros: Probaría diferentes tasas de aprendizaje (η) para el algoritmo de descenso 
# de gradiente. Una tasa demasiado alta puede hacer que el modelo "salte" la solución óptima, mientras 
# que una muy baja puede hacer que el entrenamiento sea muy lento. También podría ajustar el tamaño del 
# lote y el número de épocas.
# Regularización: Para combatir el sobreajuste, aplicaría técnicas como la regularización L1 o L2, o el 
# abandono (dropout) en las capas ocultas para reducir la dependencia de la red de neuronas específicas.
# Ingeniería de características: Podría crear nuevas características a partir de los datos existentes 
# (por ejemplo, la relación entre ingresos y edad) para darle al modelo información más relevante y de 
# mayor calidad.

# Parte 5: Reflexión Final (2 puntos)
# Pregunta 9:
# ¿Cuáles consideras que son las principales ventajas y desventajas de usar una red neuronal para 
# resolver problemas como este de predicción de compras, en comparación con otros métodos tradicionales 
# de machine learning?

# Ventajas de usar una red neuronal para la predicción de compras:
# Aprendizaje de patrones complejos: Las redes neuronales son excelentes para encontrar relaciones no 
# lineales y complejas en los datos, algo que los métodos tradicionales podrían pasar por alto.
# Escalabilidad: Pueden manejar grandes volúmenes de datos y un alto número de características 
# (atributos del cliente) de manera eficiente.
# Adaptabilidad: A diferencia de algunos modelos tradicionales que requieren una gran cantidad de 
# ingeniería de características manual, las redes neuronales pueden aprender automáticamente las 
# características más importantes de los datos.
# Desventajas en comparación con otros métodos de machine learning:
# Necesidad de grandes cantidades de datos: Las redes neuronales suelen requerir un gran conjunto de 
# datos para entrenar correctamente y evitar el sobreajuste.
# Falta de interpretabilidad: El funcionamiento interno de una red neuronal a menudo se considera una 
# "caja negra", lo que dificulta explicar por qué el modelo tomó una decisión específica (por ejemplo, 
# por qué predijo que un cliente compraría).
# Alto costo computacional: El entrenamiento de una red neuronal puede ser intensivo en recursos y 
# requerir hardware especializado (como GPUs), lo que lo hace más costoso y lento que el entrenamiento 
# de modelos más simples como la regresión logística o los árboles de decisión.

# Pregunta 10:
# Imagina que tienes que presentar este proyecto a un cliente no técnico. ¿Cómo explicarías de manera 
# simple cómo funciona una red neuronal y qué tipo de resultados puede proporcionar para la predicción 
# de compras?

# Le explicaría a un cliente no técnico que la red neuronal es como un "cerebro digital" que aprende a 
# tomar decisiones. Le diría que le damos a este "cerebro" muchos ejemplos de clientes del pasado, con 
# sus características (edad, ingresos, etc.) y si compraron o no. 
# El "cerebro digital" observa todos estos ejemplos y aprende a identificar patrones. Por ejemplo, 
# podría descubrir que los clientes entre 30 y 40 años con ingresos altos son más propensos a comprar 
# un producto. Una vez que el "cerebro" ha aprendido, podemos darle los datos de un nuevo cliente y le 
# pedirá que nos diga la probabilidad de que ese cliente compre.
# El resultado sería una predicción clara, como "Hay un 85% de probabilidad de que este cliente compre". 
# Con esta información, la empresa podría tomar decisiones más inteligentes, como enviar ofertas 
# especiales solo a los clientes con una alta probabilidad de compra, lo que les permitiría ser más 
# eficientes y aumentar sus ventas.