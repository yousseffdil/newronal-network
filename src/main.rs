use rand::Rng;
use std::fs;
use std::io;

#[derive(Debug)]
struct LinearModel {
    w: f64,
    b: f64,
    lr: f64,
}

impl LinearModel {
    fn new(lr: f64) -> Self {
        let mut rng = rand::thread_rng();
        Self {
            w: rng.gen_range(-1.0..1.0),
            b: rng.gen_range(-1.0..1.0),
            lr,
        }
    }

    fn forward(&self, x: f64) -> f64 {
        self.w * x + self.b
    }

    fn train(&mut self, x_data: &Vec<f64>, y_data: &Vec<f64>, epochs: usize) {
        let n = x_data.len() as f64;
        for epoch in 0..epochs {
            let mut dw = 0.0;
            let mut db = 0.0;

            for (x, y) in x_data.iter().zip(y_data.iter()) {
                let y_pred = self.forward(*x);
                let error = y - y_pred;
                dw += -2.0 * error * x;
                db += -2.0 * error;
            }

            dw /= n;
            db /= n;

            self.w -= self.lr * dw;
            self.b -= self.lr * db;
        }
    }

    /// Guardar modelo en un archivo
    fn save(&self, path: &str) {
        let content = format!("{} {}", self.w, self.b);
        fs::write(path, content).expect("No se pudo guardar el modelo");
    }

    /// Cargar modelo desde un archivo
    fn load(path: &str, lr: f64) -> Option<Self> {
        if let Ok(content) = fs::read_to_string(path) {
            let parts: Vec<&str> = content.trim().split_whitespace().collect();
            if parts.len() == 2 {
                if let (Ok(w), Ok(b)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                    return Some(Self { w, b, lr });
                }
            }
        }
        None
    }
}

fn main() {
    let x_data = vec![-40.0, -10.0, 0.0, 8.0, 15.0, 22.0, 38.0];
    let y_data = x_data.iter().map(|c| c * 1.8 + 32.0).collect::<Vec<f64>>();

    let mut model = if let Some(m) = LinearModel::load("modelo.txt", 0.0005) {
        println!("Modelo cargado desde archivo.");
        m
    } else {
        println!("⚠️ No se encontró modelo. Entrenando uno nuevo...");
        let mut m = LinearModel::new(0.0005);
        m.train(&x_data, &y_data, 20000);
        m.save("modelo.txt");
        println!("Modelo entrenado y guardado en modelo.txt");
        m
    };

    println!("\nAhora puedes convertir Celsius a Fahrenheit o Kelvin.");
    println!("Escribe un número en °C, o usa: 'exit' para salir, 'kelvin' para activar K.\n");

    let mut use_kelvin = false;

    loop {
        println!("Introduce grados Celsius:");

        let mut input = String::new();
        io::stdin().read_line(&mut input).expect("Error al leer");
        let input = input.trim();

        if input.eq_ignore_ascii_case("exit") {
            println!("Saliendo...");
            break;
        }

        if input.eq_ignore_ascii_case("kelvin") {
            use_kelvin = !use_kelvin;
            println!("Modo Kelvin: {}", if use_kelvin { "ON" } else { "OFF" });
            continue;
        }

        match input.parse::<f64>() {
            Ok(celsius) => {
                if use_kelvin {
                    let kelvin = celsius + 273.15;
                    println!("{celsius} °C -> {kelvin:.2} K\n");
                } else {
                    let pred = model.forward(celsius);
                    println!(
                        "{celsius} °C -> Predicción: {pred:.2} °F (Real: {:.2} °F)\n",
                        celsius * 1.8 + 32.0
                    );
                }
            }
            Err(_) => {
                println!("Entrada no válida.\n");
            }
        }
    }
}
