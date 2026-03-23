import numpy as np
import matplotlib.pyplot as plt
import os


class AlphaScheduler:
    def __init__(self, num_epochs=50, alpha_start=0, linear_increment=0.001, alpha_end=100):
        self.num_epochs = num_epochs
        self.alpha_start = alpha_start
        self.linear_increment = linear_increment
        self.alpha_end = alpha_end
        self.linear_phase_end = int(0.33 * num_epochs)
        self.x_0 = num_epochs * 0.66
        self.k = 0.3

        self.figures_path = "utils/tools/figures"
        if not os.path.exists(self.figures_path):
            os.makedirs(self.figures_path)

    def set_linear_slope(self, increment):
        """Adjust the linear growth increment."""
        self.linear_increment = increment

    def set_logistic_steepness(self, k):
        """Adjust the steepness of the logistic curve."""
        self.k = k

    def alpha_value(self, epoch):
        # Linear growth phase
        if epoch <= self.linear_phase_end:
            return self.alpha_start + (epoch - 1) * self.linear_increment
        # Logistic growth phase
        else:
            logistic_part = self.alpha_end / (1 + np.exp(-self.k * (epoch - self.x_0)))
            correction = self.alpha_end / (1 + np.exp(-self.k * (self.linear_phase_end + 1 - self.x_0)))
            return logistic_part + self.alpha_start + self.linear_phase_end * self.linear_increment - correction

    def generate_alpha_values(self):
        return [self.alpha_value(epoch) for epoch in range(1, self.num_epochs + 1)]

    def plot_alpha_values(self, alphas):
        filename = os.path.join(self.figures_path, "alpha_over_epochs.png")

        plt.plot(range(1, len(alphas) + 1), alphas, '-o')
        plt.xlabel('Epoch')
        plt.ylabel('Alpha')
        plt.title('Alpha value over Epochs')
        plt.grid(True)
        plt.savefig(filename, dpi=300)

    def print_alpha_values(self, alphas):
        for epoch, alpha in enumerate(alphas, start=1):
            print(f"Epoch {epoch}: Alpha = {alpha:.5f}")

# # Checking:
# scheduler = AlphaScheduler(num_epochs=100, alpha_start=0.00001, linear_increment=0.00001, alpha_end=0.001)
# scheduler.set_linear_slope(0.00001)  # Increase linear slope
# scheduler.set_logistic_steepness(0.3)  # Increase logistic steepness
# alphas = scheduler.generate_alpha_values()
# scheduler.print_alpha_values(alphas)
# scheduler.plot_alpha_values(alphas, path="utils/tools/figures")

