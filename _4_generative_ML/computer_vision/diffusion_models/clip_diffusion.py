import torch
from PIL import Image
from tqdm.auto import tqdm

from diffusers import StableDiffusion3Pipeline, DiffusionPipeline
from transformers import CLIPTextModel, CLIPTokenizer, CLIPModel, CLIPProcessor
from diffusers import AutoencoderKL, UNet2DConditionModel, PNDMScheduler
from diffusers import LMSDiscreteScheduler, DDPMScheduler


from .diffuser_model import Diffuser_Model



my_device = 'cuda' if torch.cuda.is_available() else 'cpu'


class Clip_Diffusion(Diffuser_Model):
    
    def __init__(
        self, 
        model_configuration: dict = {}, 
        results_path: str = '', 
        model_name: str = '', 
        tokenizer_name: str = None, 
        verbose: bool = True, 
        **kwargs
    ):
        
        super().__init__(
            model_configuration=model_configuration,
            results_path=results_path, 
            model_name=model_name, 
            verbose=verbose, 
            **kwargs
        )
        
        self.height = 512                        # default height of Stable Diffusion
        self.width = 512                         # default width of Stable Diffusion
        
        self.num_inference_steps = 100           # Number of denoising steps
        self.guidance_scale = 7.5               # Scale for classifier-free guidance
        self.scaling_factor = 1 / 0.18215
        
        self.generator = torch.manual_seed(0)    # Seed generator to create the inital latent noise
        
        prompt = ["a photograph of an astronaut riding a horse"]
        self.batch_size = 1 # len(prompt)
        
        self.model_name = "CompVis/stable-diffusion-v1-4" if self.model_name=='' else self.model_name
        self.tokenizer_name = "openai/clip-vit-large-patch14" if tokenizer_name is None else tokenizer_name
        self.device = my_device
        
        return
    
    
    def configure_model(self):
        
        self.pipeline = DiffusionPipeline.from_pretrained("")
        
        return
    
    
    def prepare_model(self, device=None, callback_fn=None):
        
        self.device = my_device if device is not None else self.device
        
        # 1. Load the autoencoder model which will be used to decode the latents into image space. 
        self.vae = AutoencoderKL.from_pretrained(self.model_name, subfolder="vae")
        # self.scaling_factor = self.vae.config.scaling_factor
        
        # 2. Load the tokenizer and text encoder to tokenize and encode the text. 
        self.tokenizer = CLIPTokenizer.from_pretrained(self.tokenizer_name)
        self.text_encoder = CLIPTextModel.from_pretrained(self.tokenizer_name)
        
        # self.model_feature = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        # self.model_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        
        # 3. The UNet model for generating the latents.
        self.unet = UNet2DConditionModel.from_pretrained(self.model_name, subfolder="unet")
        
        self.vae.to(self.device)
        self.text_encoder.to(self.device)
        self.unet.to(self.device) 
        
        """
        This is the scheduler that is used in ways that I don't yet know. I will keep making notes here for future learning.
        """
        # self.scheduler = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)
        self.scheduler = DDPMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)
        # configure scheduler with the given time-steps
        
        return
    
    
    def generate_conditional_and_unconditional_embeddings(self, prompt: list[str]):
        # first convert the input text into embeddings - these are used to guide the generation
        text_input = self.tokenizer(prompt, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
        text_embeddings = self.text_encoder(text_input.input_ids.to(self.device))[0]
        
        # following are unconditional embeddings for classifier-free guidance, which are just the embeddings for the padding token (empty text)
        max_length = text_input.input_ids.shape[-1]
        uncond_input = self.tokenizer(
            [""]*len(prompt), padding="max_length", max_length=max_length, return_tensors="pt"
        )
        uncond_embeddings = self.text_encoder(uncond_input.input_ids.to(self.device))[0]
        
        # For classifier-free guidance, we need to do two forward passes: 
        # one with the conditioned input (text_embeddings), and 
        # another with the unconditional embeddings (uncond_embeddings). 
        # In practice, we can concatenate both into a single batch to avoid doing two forward passes.
        return torch.cat([uncond_embeddings, text_embeddings])
    
    
    def generate_random_latents(self, batch_size: int=1):
        
        self.batch_size = batch_size
        
        # initial random noise known as latent
        latents = torch.randn(
            (self.batch_size, self.unet.config.in_channels, self.height // 8, self.width // 8),
            generator=self.generator,
        )
        latents = latents.to(self.device)
        
        # The K-LMS scheduler needs to multiply the latents by its sigma values.
        # TODO: Learn why?
        return latents * self.scheduler.init_noise_sigma
    
    
    def guide(self, noise_pred_uncond, noise_pred_text):
        return noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)
    
    
    def denoise_latents(self, latents, prompt, num_inference_steps: int=None):
        
        text_embeddings = self.generate_conditional_and_unconditional_embeddings(prompt)
        self.scheduler.set_timesteps(self.num_inference_steps if num_inference_steps is None else num_inference_steps)
        # print(latents.shape, text_embeddings.shape)
        
        for t in tqdm(self.scheduler.timesteps):
            # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, timestep=t)
            
            # predict the noise residual
            with torch.no_grad():
                noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample
                
            # perform guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = self.guide(noise_pred_uncond, noise_pred_text)
            
            # compute the previous noisy sample x_t -> x_t-1
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample
            
        return latents
    
    
    def generate(self, prompt: list[str]):
        
        latents = self.generate_random_latents(batch_size=len(prompt))
        
        latents = self.denoise_latents(latents, prompt)
        
        # We now use the vae to decode the generated latents back into the image
        # scale and decode the image latents with vae
        latents = self.scaling_factor * latents
        with torch.no_grad():
            image = self.vae.decode(latents).sample
            
        return image
    
    
    def get_pil_image_from_torch_images(self, image):
        
        # the image is finally converted to pil image
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.detach().cpu().permute(0, 2, 3, 1).numpy()
        images = (image * 255).round().astype("uint8")
        pil_images = [Image.fromarray(image) for image in images]
        
        return pil_images[0]
    
    
    def call(self, prompt='A cat holding a sign that says hello world'):

        image = self.generate([prompt])[0]
        
        return image
    
    
    