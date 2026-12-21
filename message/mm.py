# Save prediction results
result = pd.DataFrame({
    "y_true": y_true.numpy(),
    "y_pred": y_pred.numpy()
})

output_dir = Path("./results") / Path(args.save_dir).name
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / f"{split}_predictions.csv"

result.to_csv(output_path, index=False)

print(f"Results saved to: {output_path}")
print(f"MAE: {torch.abs(y_true - y_pred).mean().item():.6f}")