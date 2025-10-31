
# type: ignore
def _build_model_optimizer_diffusion(self, model_config: ModelConfig, fsdp_config: FSDPConfig, optim_config: Optional[OptimConfig], role: Literal["actor", "critic", "ref"]):
    if "wan" in model_config.model_path.lower():
                    model = WanPipeline.from_pretrained(
                        model_config.model_path,
                        torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                    ).transformer

    fsdp_module = FSDP(
                model,
                sharding_strategy=sharding_strategy,
                cpu_offload=cpu_offload,
                auto_wrap_policy=auto_wrap_policy,
                mixed_precision=mixed_precision,
                param_init_fn=param_init_fn,
                device_id=torch.cuda.current_device(),
                sync_module_states=sync_module_states,
                forward_prefetch=False,
                use_orig_params=fsdp_config.use_orig_params,
                device_mesh=self.device_mesh,
                backward_prefetch = None,
            )
    if role in ["actor", "critic"]:
                self.fsdp_module = fsdp_module


def _build_rollout_diffusion(self) -> None:
        if "wan" in self.config.actor.model.model_path.lower():
            self.rollout = WanRollout(
                model_path=self.config.actor.model.model_path,
                config=self.config.rollout,
            )

class WanRollout(BaseRollout):
    def __init__(
        self,
        model_path: str,
        config: RolloutConfig,
    ):
        """A diffusion rollout based on Wan2.1-T2V-1.3B

        Args:
            module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
        """
        super().__init__()
        self.rank = int(os.getenv("RANK", "0"))
        self.config = config
        if config.tensor_parallel_size > torch.distributed.get_world_size():
            raise ValueError("Tensor parallelism size should be less than world size.")

        if config.max_num_batched_tokens < config.prompt_length + config.response_length:
            raise ValueError("max_num_batched_tokens should be greater than prompt_length + response_length.")
        self.pipeline = WanPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="balanced",
        )

 @torch.no_grad()
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        prompt_embeds = prompts.batch["prompt_embeds"].squeeze(1)
        negative_prompt_embeds = prompts.batch["negative_prompt_embeds"].squeeze(1)
        batch_size = prompt_embeds.size(0)
        # print("*** rollout prompt_embeds ***", prompt_embeds.shape)
        # sample
        # with autocast():
        if isinstance(self.pipeline, WanTransformer3DModel):
            print("Using WanTransformer3DModel for rollout generation.")
        with torch.no_grad():
            videos, latents, log_probs, kls = wan_pipeline_with_logprob(
                self.pipeline,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                num_inference_steps=self.config.num_steps,
                guidance_scale=self.config.guidance_scale,
                output_type="pt",
                return_dict=False,
                height=self.config.height,
                width=self.config.width, 
                num_frames=self.config.num_frames,
        )