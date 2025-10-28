import numpy as np

# Para garantir que os resultados aleatórios sejam os mesmos toda vez que rodar
np.random.seed(42)

class NeuralNetwork:
    """
    Implementação de uma Rede Neural simples com 1 camada oculta,
    treinada via backpropagation.
    """
    def __init__(self, input_size, hidden_size, output_size):
        # Inicializa pesos e biases
        # W1: (input_size x hidden_size)
        # W2: (hidden_size x output_size)
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))
        
        # Variáveis para guardar valores intermediários
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.a2 = None # (y_hat)

    def _sigmoid(self, x):
        """Função de ativação Sigmoide"""
        return 1 / (1 + np.exp(-x))

    def _sigmoid_derivative(self, x_activated):
        """Derivada da Sigmoide (entrada é o valor já ativado)"""
        return x_activated * (1 - x_activated)

    def _mse_loss(self, y_true, y_pred):
        """Função de Erro Quadrático Médio (Loss)"""
        return np.mean(np.square(y_true - y_pred))

    def forward(self, X):
        """Etapa de Feedforward (Propagação para frente)"""
        # Camada Oculta
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self._sigmoid(self.z1)
        
        # Camada de Saída
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self._sigmoid(self.z2) # a2 é a nossa previsão (y_hat)
        return self.a2

    def backward(self, X, y, y_hat, learning_rate):
        """Etapa de Backpropagation (Ajuste dos pesos)"""
        
        # 1. Erro e delta da Camada de Saída (delta_2)
        # O gradiente do MSE é (y_hat - y), mas usamos (y - y_hat)
        # para aplicar o gradiente ascendente (somando) em vez de descendente.
        error_output = (y - y_hat)
        delta_2 = error_output * self._sigmoid_derivative(y_hat)
        
        # 2. Gradientes para W2 e b2
        dW2 = np.dot(self.a1.T, delta_2)
        db2 = np.sum(delta_2, axis=0, keepdims=True)
        
        # 3. Erro e delta da Camada Oculta (delta_1)
        # Propaga o erro delta_2 para trás
        error_hidden = np.dot(delta_2, self.W2.T)
        delta_1 = error_hidden * self._sigmoid_derivative(self.a1)

        # 4. Gradientes para W1 e b1
        dW1 = np.dot(X.T, delta_1)
        db1 = np.sum(delta_1, axis=0, keepdims=True)

        # 5. Atualizar os pesos e biases
        self.W1 += learning_rate * dW1
        self.b1 += learning_rate * db1
        self.W2 += learning_rate * dW2
        self.b2 += learning_rate * db2

    def train(self, X, y, epochs, learning_rate, print_every=1000):
        """Loop de treinamento da rede"""
        for epoch in range(epochs):
            # Passa todos os dados de uma vez (batch gradient descent)
            y_hat = self.forward(X)
            self.backward(X, y, y_hat, learning_rate)
            
            if (epoch % print_every) == 0 or epoch == epochs - 1:
                loss = self._mse_loss(y, y_hat)
                print(f'Epoch {epoch:5d} / {epochs-1} | Loss: {loss:.6f}')

    def predict(self, X):
        """Realiza uma previsão (apenas o feedforward)"""
        return self.forward(X)

# =============================================================================
# --- Parte 1: Problema do XOR ---
# =============================================================================
print("--- Parte 1: Problema do XOR ---")
print("Treinando a rede para o XOR...")

# 1. Dados
X_xor = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y_xor = np.array([
    [0],
    [1],
    [1],
    [0]
])

# 2. Inicializar e Treinar a Rede
# Estrutura: 2 entradas, 2 neurônios ocultos, 1 saída
nn_xor = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
nn_xor.train(X_xor, y_xor, epochs=15000, learning_rate=0.3, print_every=1000)

# 3. Mostrar Resultados
predictions_xor = nn_xor.predict(X_xor)
print("\nPredições Finais (XOR):")
for i in range(len(X_xor)):
    print(f"Entrada: {X_xor[i]} | Esperado: {y_xor[i]} | Previsto: {predictions_xor[i][0]:.4f} (Arredondado: {predictions_xor[i].round()[0]})")


# =============================================================================
# --- Parte 2: Display de 7 Segmentos (10 Saídas One-Hot) ---
# =============================================================================
print("\n" + "="*70)
print("--- Parte 2: Display de 7 Segmentos (10 Saídas One-Hot) ---")
print("Treinando a rede para o display...")

# 1. Dados (Conforme sua imagem: a, b, c, d, e, f, g)
X_7seg = np.array([
    [1, 1, 1, 1, 1, 1, 0],  # 0
    [0, 1, 1, 0, 0, 0, 0],  # 1
    [1, 1, 0, 1, 1, 0, 1],  # 2
    [1, 1, 1, 1, 0, 0, 1],  # 3
    [0, 1, 1, 0, 0, 1, 1],  # 4
    [1, 0, 1, 1, 0, 1, 1],  # 5
    [1, 0, 1, 1, 1, 1, 1],  # 6
    [1, 1, 1, 0, 0, 0, 0],  # 7
    [1, 1, 1, 1, 1, 1, 1],  # 8
    [1, 1, 1, 1, 0, 1, 1]   # 9
])

# Saídas Y (10x10) para One-Hot (usando np.eye para criar a matriz identidade)
y_7seg = np.eye(10)

# 2. Inicializar e Treinar a Rede
# Estrutura: 7 entradas, 5 neurônios ocultos, 10 saídas
nn_7seg = NeuralNetwork(input_size=7, hidden_size=5, output_size=10)
# Este problema é mais complexo, pode precisar de mais épocas e ajuste da taxa
nn_7seg.train(X_7seg, y_7seg, epochs=30000, learning_rate=0.05, print_every=5000)

# 3. Mostrar Resultados
predictions_7seg = nn_7seg.predict(X_7seg)
# Para saída One-Hot, o dígito previsto é o índice (0-9) do neurônio com maior valor
predicted_digits = np.argmax(predictions_7seg, axis=1)
expected_digits = np.arange(10)

print("\nPredições Finais (7-Segmentos):")
print(f"Dígitos Esperados: {expected_digits}")
print(f"Dígitos Previstos: {predicted_digits}")

accuracy = np.mean(predicted_digits == expected_digits)
print(f"\nAcurácia no conjunto de treino: {accuracy * 100:.2f}%")


# =============================================================================
# --- Parte 3: Teste de Robustez (Ruído) ---
# =============================================================================
print("\n" + "="*70)
print("--- Parte 3: Teste de Robustez (Ruído) ---")

# Teste 1: Pegar o dígito '8' e quebrar um segmento
# Original '8': [1, 1, 1, 1, 1, 1, 1]
digit_8_original = X_7seg[8:9] # Usar [8:9] para manter como matriz 2D
pred_8_orig = np.argmax(nn_7seg.predict(digit_8_original))
print(f"Predição para '8' original [1,1,1,1,1,1,1]: {pred_8_orig}")

# '8' com ruído (segmento 'f' (índice 5) falhou)
digit_8_noisy = np.array([[1, 1, 1, 1, 1, 0, 1]])
pred_8_noisy = np.argmax(nn_7seg.predict(digit_8_noisy))
print(f"Predição para '8' com ruído [1,1,1,1,1,0,1]: {pred_8_noisy}")

# Teste 2: Pegar o dígito '1' e adicionar um segmento
# Original '1': [0, 1, 1, 0, 0, 0, 0]
digit_1_original = X_7seg[1:2]
pred_1_orig = np.argmax(nn_7seg.predict(digit_1_original))
print(f"\nPredição para '1' original [0,1,1,0,0,0,0]: {pred_1_orig}")

# '1' com ruído (segmento 'a' (índice 0) ativou por engano)
digit_1_noisy = np.array([[1, 1, 1, 0, 0, 0, 0]]) # (Virou um '7')
pred_1_noisy = np.argmax(nn_7seg.predict(digit_1_noisy))
print(f"Predição para '1' com ruído [1,1,1,0,0,0,0]: {pred_1_noisy}")