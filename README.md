## Descripción General

Este código implementa un modelo de **regresión lineal simple** para convertir temperaturas de Celsius a Fahrenheit usando aprendizaje automático. Aunque el problema tiene una solución matemática exacta (F = 1.8C + 32), este código demuestra cómo un modelo puede aprender esta relación mediante **descenso de gradiente**.

## Procesos de Álgebra Lineal

### 1. **Modelo Lineal (Ecuación de la Recta)**

```rust
fn forward(&self, x: f64) -> f64 {
    self.w * x + self.b
}
```

**Proceso de álgebra lineal:**
- Implementa la ecuación fundamental: **y = wx + b**
- `w` (weight/peso): pendiente de la recta
- `b` (bias/sesgo): intersección con el eje Y
- Es una **transformación afín** en ℝ¹ → ℝ¹

**Interpretación geométrica:**
- Define una recta en el espacio bidimensional
- `w` controla la inclinación
- `b` controla el desplazamiento vertical

### 2. **Función de Pérdida (Error Cuadrático Medio)**

```rust
let error = y - y_pred;
```

**Proceso de álgebra lineal:**
- Calcula el **vector de residuos**: e = y - ŷ
- La función de pérdida implícita es: **L = (1/n) Σ(yᵢ - ŷᵢ)²**
- Esta es la **norma L²** del vector de errores al cuadrado
- Mide la distancia euclidiana entre predicciones y valores reales

### 3. **Cálculo de Gradientes (Derivadas Parciales)**

```rust
for (x, y) in x_data.iter().zip(y_data.iter()) {
    let y_pred = self.forward(*x);
    let error = y - y_pred;
    dw += -2.0 * error * x;
    db += -2.0 * error;
}
```

**Proceso de álgebra lineal:**

Dado L = (1/n) Σ(yᵢ - (wxᵢ + b))², se calculan las derivadas parciales:

- **∂L/∂w = -(2/n) Σ(yᵢ - ŷᵢ) · xᵢ**
  - Producto escalar entre el vector de errores y el vector de características
  - Indica la dirección de mayor cambio respecto a `w`

- **∂L/∂b = -(2/n) Σ(yᵢ - ŷᵢ)**
  - Suma de todos los errores (producto punto con vector de unos)
  - Indica la dirección de mayor cambio respecto a `b`

**Interpretación vectorial:**
```
dw = -2 · eᵀ · x  (producto escalar de vectores)
db = -2 · eᵀ · 1  (suma de componentes)
```

### 4. **Promedio de Gradientes**

```rust
dw /= n;
db /= n;
```

**Proceso de álgebra lineal:**
- Normalización por el número de muestras
- **Operación escalar**: multiplica el vector gradiente por (1/n)
- Convierte la suma en promedio para estabilidad numérica
- Previene que el tamaño del dataset afecte la magnitud del gradiente

### 5. **Descenso de Gradiente (Actualización de Parámetros)**

```rust
self.w -= self.lr * dw;
self.b -= self.lr * db;
```

**Proceso de álgebra lineal:**
- **Actualización vectorial**: θₙₑw = θₒₗd - α∇L(θ)
- Donde θ = [w, b]ᵀ es el vector de parámetros
- α (learning rate) es un escalar que controla el tamaño del paso
- ∇L es el vector gradiente

**Interpretación geométrica:**
- Se mueve en la dirección opuesta al gradiente (descenso)
- El gradiente apunta hacia el máximo; su negativo hacia el mínimo
- Es una **traslación en el espacio de parámetros**

### 6. **Inicialización Aleatoria**

```rust
fn new(lr: f64) -> Self {
    let mut rng = rand::thread_rng();
    Self {
        w: rng.gen_range(-1.0..1.0),
        b: rng.gen_range(-1.0..1.0),
        lr,
    }
}
```

**Proceso de álgebra lineal:**
- Genera un punto aleatorio en el espacio [-1, 1] × [-1, 1]
- Define el **punto inicial** para la optimización
- Rompe la simetría para permitir que el gradiente tenga dirección

## Resumen de Conceptos de Álgebra Lineal Utilizados

1. **Transformación Afín**: y = Ax + b
2. **Producto Escalar**: dw = eᵀx
3. **Norma Euclidiana**: Error medido como ||e||²
4. **Vectores de Gradiente**: [∂L/∂w, ∂L/∂b]ᵀ
5. **Multiplicación Escalar**: α · ∇L
6. **Suma de Vectores**: θₙₑw = θₒₗd + Δθ
7. **Espacios Vectoriales**: Los parámetros viven en ℝ²

## Flujo del Algoritmo

1. **Inicialización**: Crear vector de parámetros aleatorio θ₀ ∈ ℝ²
2. **Forward Pass**: Calcular ŷ = Xθ (transformación lineal)
3. **Cálculo de Error**: e = y - ŷ (resta vectorial)
4. **Backward Pass**: Calcular ∇L(θ) (derivadas parciales)
5. **Actualización**: θ ← θ - α∇L(θ) (descenso en el gradiente)
6. **Repetir** pasos 2-5 durante n épocas

## Relación con Celsius-Fahrenheit

El modelo aprende que:
- **w ≈ 1.8** (pendiente de la conversión)
- **b ≈ 32.0** (punto de congelación del agua)

Estos valores minimizan la función de pérdida cuadrática en el espacio de parámetros ℝ².