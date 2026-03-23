from models.model_training import DVPFTrainer
from models.model_evaluation import DVPFEvaluator
from models.model_initialization import initialize_models_and_optimizers
from models.model_storage import save_models
# from models.model_storage import save_embeddings


class DVPFExperiment:
    def __init__(self, cfg, dataset_cfg, experiment_cfg):
        # Store the configuration and other necessary information
        self.cfg = cfg
        self.dataset_cfg = dataset_cfg
        self.experiment_cfg = experiment_cfg

    def run_experiment(self, alpha, train_loader, val_loader, test_loader):
        raise NotImplementedError("This method should be implemented in a subclass")


class DVPFImageExperiment(DVPFExperiment):

    def __init__(self, cfg, dataset_cfg, experiment_cfg, dataset_name, subdataset_name, 
                 sensitive_attribute_name, utility_attribute_name,
                 backbone=None, backbone_trained_dataset=None):
        super().__init__(cfg, dataset_cfg, experiment_cfg)
        self.dataset_name = dataset_name
        self.subdataset_name = subdataset_name
        self.sensitive_attribute_name = sensitive_attribute_name
        self.utility_attribute_name = utility_attribute_name

        self.backbone = backbone or self.dataset_cfg.get('backbone', None) 
        self.backbone_trained_dataset = backbone_trained_dataset or self.dataset_cfg.get('backbone_trained_dataset', None)

    def run_experiment(self, alpha, train_loader, val_loader, test_loader):

        # Initialize models and optimizers
        results = initialize_models_and_optimizers(self.cfg, self.dataset_cfg, self.dataset_name, self.sensitive_attribute_name, self.utility_attribute_name)

        if len(results) == 9:
            encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator, prior_generator, optimizers, scheduler = results
        elif len(results) == 8:
            encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, prior_generator, optimizers, scheduler = results
            uncertainty_output_discriminator = None
        else:
            raise ValueError(f"Unexpected number of values ({len(results)}) returned by initialize_models_and_optimizers")

        # initial_epochs = self.cfg.experiments.initial_epochs
        initial_epochs = self.cfg.initial_epochs

        # Initialize the trainer
        trainer = DVPFTrainer(self.cfg, encoder, utility_decoder, uncertainty_decoder,
                              latent_discriminator,
                              utility_output_discriminator, uncertainty_output_discriminator,
                              prior_generator,
                              optimizers, scheduler,
                              alpha, val_loader, initial_epochs)

        # Train the model
        encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, prior_generator, avg_epoch_losses = trainer.train_dvpf(train_loader)

        # Save the final models
        save_models(self.cfg, self.experiment_cfg,
                    encoder, utility_decoder, uncertainty_decoder, 
                    latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator,
                    prior_generator,
                    self.dataset_name, self.subdataset_name,
                    self.sensitive_attribute_name, self.utility_attribute_name,
                    self.backbone, self.backbone_trained_dataset,
                    alpha)

        # Initialize the DVPFEvaluator
        evaluator = DVPFEvaluator(self.cfg, self.experiment_cfg, encoder, utility_decoder, uncertainty_decoder,
                                  latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator,
                                  prior_generator, alpha, 
                                  self.dataset_name, self.subdataset_name,
                                  self.sensitive_attribute_name, self.utility_attribute_name,
                                  self.backbone, self.backbone_trained_dataset)

        # Evaluate the DVPF model
        embeddings_and_labels = evaluator.calculate_embedding(train_loader, test_loader)

        # evaluator.plot_losses_subplots(avg_epoch_losses['utility_loss'], avg_epoch_losses['val_loss'])
        evaluator.plot_losses_subplots(avg_epoch_losses, "Losses per Epoch")  # Pass the entire avg_epoch_losses dict

        # evaluator.visualize_results(test_loader)

        evaluator.generate_attribute_reports_and_matrices(test_loader)

        # evaluator.evaluate_reconstruction(test_loader)

        # mi = evaluator.estimate_mutual_information(embeddings_and_labels)
        # print(f"Mutual Information (Train): {mi['train']}")
        # print(f"Mutual Information (Validation): {mi['val']}")
        # print(f"Mutual Information (Test): {mi['test']}")



class DVPFEmbeddingExperiment(DVPFExperiment):

    def __init__(self, cfg, dataset_cfg, experiment_cfg, dataset_name, sensitive_attribute_name, utility_attribute_name):
        super().__init__(cfg, dataset_cfg, experiment_cfg)
        self.dataset_name = dataset_name
        self.sensitive_attribute_name = sensitive_attribute_name
        self.utility_attribute_name = utility_attribute_name

        self.backbone = self.dataset_cfg.backbone 
        self.backbone_trained_dataset = self.dataset_cfg.backbone_trained_dataset 

    def run_experiment(self, alpha, train_loader, val_loader, test_loader):

        # Initialize models and optimizers based on embeddings
        results = initialize_models_and_optimizers(self.cfg, self.dataset_cfg, self.dataset_name, self.sensitive_attribute_name, self.utility_attribute_name)

        if len(results) == 9:
            encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator, prior_generator, optimizers, scheduler = results
        elif len(results) == 8:
            encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, prior_generator, optimizers, scheduler = results
            uncertainty_output_discriminator = None
        else:
            raise ValueError("Unexpected number of values returned by initialize_models_and_optimizers")

        # Train the model
        trainer = DVPFTrainer(self.cfg, encoder, utility_decoder, uncertainty_decoder, 
                              latent_discriminator, 
                              utility_output_discriminator, uncertainty_output_discriminator, 
                              prior_generator, 
                              optimizers, scheduler, 
                              alpha, val_loader, self.cfg.initial_epochs) #self.cfg.experiments.initial_epochs

        encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, prior_generator, avg_epoch_losses = trainer.train_dvpf(train_loader)
        
        # Save the final models
        save_models(self.cfg, self.experiment_cfg,
                    encoder, utility_decoder, uncertainty_decoder,
                    latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator, 
                    prior_generator,
                    self.dataset_name, None, 
                    self.sensitive_attribute_name, self.utility_attribute_name,
                    self.backbone, self.backbone_trained_dataset,
                    alpha)

        # Initialize the DVPFEvaluator for embeddings
        evaluator = DVPFEvaluator(self.cfg, self.experiment_cfg, encoder, utility_decoder, uncertainty_decoder, 
                                latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator, 
                                prior_generator, alpha, self.dataset_name, None, 
                                self.sensitive_attribute_name, self.utility_attribute_name,
                                self.backbone, self.backbone_trained_dataset)

        # Evaluate the model
        # embeddings_labels = evaluator.calculate_embedding(train_loader, test_loader)
        reconstructed_embeddings_labels = evaluator.calculate_reconstructed_and_embedding(train_loader, test_loader)

        # evaluation and visualization steps 
        evaluator.plot_losses_subplots(avg_epoch_losses, "Losses per Epoch")

        # evaluator.generate_attribute_reports_and_matrices(test_loader)

        # mi = evaluator.estimate_mutual_information(embeddings_and_labels)
        # print(f"Mutual Information (Train): {mi['train']}")
        # print(f"Mutual Information (Test): {mi['test']}")
