import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)  # для воспроизводимости
#x^(k+1) = x^(k) - α_k * g^(k)
#f(y) ≥ f(x) + gT(y - x)
n = 10  # размерность переменной x
m = 100  # количество линейных кусков

# Генерация a_i из нормального распределения
A = np.random.randn(m, n)

b = np.random.randn(m)

#Расмотрим как в примере случайную кусочно-линейную гладкую функцию
def f(x):
    #Кусочно-линейная выпуклая функция
    print(np.max(A @ x + b), (A @ x + b))
    return np.max(A @ x + b)

# как найди субгардиент
# для одной лин функции очевидно g = gard(f) используется класс метод
# что произойдет если f = max(f1, f2)?
# gardient вычислется как для обычной линейной функции случ 1, но в точке пересечения f1 f2
#происходит аналогия с |x| субгардиентов в много
# 0 in df(x*), где λ∈[0,1]
#∂f(x) = conv{ ∇f_i(x) : f_i(x) = f(x) } => любой элемент из множества подходит для метода
def subgradient(x):
    """Возвращает субградиент: a_j, где j — индекс активного куска"""
    values = A @ x + b
    j = np.argmax(values)  # любой индекс, где достигается максимум
    return A[j]  # субградиент



#3. Метод субградиента с постоянной длиной шага
#(constant step length: alpha_k = h / ||g^(k)||)

#x^(k+1) = x^(k) - α_k * g^(k)
def subgradient_method_constant_length(x0, h, max_iter=500):
    x = x0.copy()
    f_best = f(x)
    f_best_history = [f_best]

    for k in range(max_iter):
        g = subgradient(x)
        step = h / np.linalg.norm(g)
        x -= step * g

        f_cur = f(x)
        if f_cur < f_best:
            f_best = f_cur
        f_best_history.append(f_best)

    return f_best_history



# Метод субградиента с постоянным размером шага
#(constant step size: alpha_k = h)

def subgradient_method_constant_size(x0, h, max_iter=500):
    x = x0.copy()
    f_best = f(x)
    f_best_history = [f_best]

    for k in range(max_iter):
        g = subgradient(x)
        x -= h * g

        f_cur = f(x)
        if f_cur < f_best:
            f_best = f_cur
        f_best_history.append(f_best)

    return f_best_history



# Метод субградиента с убывающим шагом (diminishing step)
#    alpha_k = a / sqrt(k+1)   (несуммируемая убывающая)

def subgradient_method_diminishing(x0, a, max_iter=500):
    x = x0.copy()
    f_best = f(x)
    f_best_history = [f_best]

    for k in range(max_iter):
        g = subgradient(x)
        alpha = a / np.sqrt(k + 1)  # уменьшающийся шаг
        x -= alpha * g

        f_cur = f(x)
        if f_cur < f_best:
            f_best = f_cur
        f_best_history.append(f_best)

    return f_best_history



# 6. Метод субградиента с квадратично суммируемым шагом
#    alpha_k = a / (k+1) (суммируемая, но не суммируемая в квадрате)

def subgradient_method_sq_summable(x0, a, max_iter=500):
    x = x0.copy()
    f_best = f(x)
    f_best_history = [f_best]

    for k in range(max_iter):
        g = subgradient(x)
        alpha = a / (k + 1)
        x -= alpha * g

        f_cur = f(x)
        if f_cur < f_best:
            f_best = f_cur
        f_best_history.append(f_best)

    return f_best_history


if __name__ == "__main__":
    # Начальная точка
    x0 = np.zeros(n)

    plt.figure(figsize=(10, 6))
    h_values = [0.5, 0.2, 0.1, 0.05]
    for h in h_values:
        hist = subgradient_method_constant_length(x0, h, max_iter=300)
        plt.semilogy(hist, label=f'step length h = {h}')

    plt.xlabel('Iteration k')
    plt.ylabel('f_best^(k) - f* (suboptimality)')
    plt.title('Subgradient method with constant step length')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()

    # Р2: постоянный размер шага (constant step size)

    plt.figure(figsize=(10, 6))
    h_vals_size = [0.5, 0.2, 0.1, 0.05]
    for h in h_vals_size:
        hist = subgradient_method_constant_size(x0, h, max_iter=300)
        plt.semilogy(hist, label=f'step size h = {h}')

    plt.xlabel('Iteration k')
    plt.ylabel('f_best^(k) - f*')
    plt.title('Subgradient method with constant step size')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()

    # 3: уменьшающиеся шаги

    plt.figure(figsize=(10, 6))

    # Diminishing step: a / sqrt(k)
    hist_dim = subgradient_method_diminishing(x0, a=0.2, max_iter=500)
    plt.semilogy(hist_dim, label=r'$\alpha_k = 0.2 / \sqrt{k}$')

    # Square summable but not summable: a / k
    hist_sq = subgradient_method_sq_summable(x0, a=0.2, max_iter=500)
    plt.semilogy(hist_sq, label=r'$\alpha_k = 0.2 / k$')

    plt.xlabel('Iteration k')
    plt.ylabel('f_best^(k) - f*')
    plt.title('Subgradient method with diminishing step rules')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 7))

    hist_cl = subgradient_method_constant_length(x0, h=0.1, max_iter=500)
    hist_cs = subgradient_method_constant_size(x0, h=0.1, max_iter=500)
    hist_dim = subgradient_method_diminishing(x0, a=0.2, max_iter=500)
    hist_sq = subgradient_method_sq_summable(x0, a=0.2, max_iter=500)

    plt.semilogy(hist_cl, label='constant step length (h=0.1)', linewidth=2)
    plt.semilogy(hist_cs, label='constant step size (h=0.1)', linewidth=2)
    plt.semilogy(hist_dim, label=r'diminishing $\alpha=0.2/\sqrt{k}$', linewidth=2)
    plt.semilogy(hist_sq, label=r'square summable $\alpha=0.2/k$', linewidth=2)

    plt.xlabel('Iteration k', fontsize=12)
    plt.ylabel('f_best^(k) - f*', fontsize=12)
    plt.title('Comparison of different step size rules in subgradient method', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()