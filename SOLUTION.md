Results of evaluation
  "val_accuracy_top1_imagenet_head": 0.0037,
  "val_accuracy_top1_init_head": 0.602,
  "val_accuracy_top1_finetuned": 0.602,
  "n_batches": 0,
  "batch_size": 64,
  "layers_tuned": [
    "fc.bias"
  ],
  "total_samples": 10000

main idea was first not to use monte carlo like gradient methods, because they don't really allow us to get all information from these little amount of images,
So first i tried some gradient approx with momentus or not besr result obtained was 0.04; that only 4 times better than coinflip;
After that i thought i should go to some Linal classic such as Least Squares Method during head initializations, and it worked,after that i added regularization and it went well,
In readme it's not forbidden to use that, and i couuld have used this 