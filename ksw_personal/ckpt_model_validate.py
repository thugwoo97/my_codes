import numpy as np
import torch




def inverse_standardization(data, mean, std):
    return data * std + mean



def validate_train_valid_test_score(model, device, train_loader, valid_loader, test_loader, mean, std):
    #train
    train_pred=[]
    train_label=[]
    train_id = []
    model.eval()
    with torch.no_grad(): 
        for batch in train_loader:
            train_label.append(batch.y)
            train_id.append(batch.sample_id)
            train_batch = batch.to(device)
            pred = model(train_batch)
            train_pred.append(pred.cpu())

    train_label = np.vstack(train_label)
    train_label = inverse_standardization(train_label, mean, std)
    train_pred = np.vstack(train_pred)
    train_pred = inverse_standardization(train_pred, mean, std)

    # valid
    valid_pred=[]
    valid_label=[]
    valid_id=[]
    model.eval()
    with torch.no_grad():
        for batch in valid_loader:
            valid_label.append(batch.y)
            valid_id.append(batch.sample_id)
            valid_batch = batch.to(device)
            pred = model(valid_batch)
            valid_pred.append(pred.cpu())

    valid_label = np.vstack(valid_label)
    valid_label = inverse_standardization(valid_label, mean, std)
    valid_pred = np.vstack(valid_pred)
    valid_pred = inverse_standardization(valid_pred, mean, std)

    # test
    test_pred=[]
    test_label=[]
    test_id=[]
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            test_label.append(batch.y)
            test_id.append(batch.sample_id)
            test_batch = batch.to(device)
            pred = model(test_batch)
            test_pred.append(pred.cpu())

    test_label = np.vstack(test_label)
    test_label = inverse_standardization(test_label, mean, std)
    test_pred = np.vstack(test_pred)
    test_pred = inverse_standardization(test_pred, mean, std)



    def mae_check(preds, targets):
        abs_error = np.abs(targets - preds)
        mae = np.nanmean(abs_error, axis=0)
        return mae

    def rmse_check(preds, targets):
        sq_error = (targets-preds)**2
        rmse = np.sqrt(np.nanmean(sq_error, axis=0))
        return rmse

    def r2_check(preds, targets):
        mean = np.nanmean(targets, axis=0)

        sum_ss_res = np.nansum((targets - preds) ** 2, axis=0)
        sum_ss_tot = np.nansum((targets - mean) ** 2, axis=0)

        return 1 - sum_ss_res / sum_ss_tot


    # 각 세트에 대한 MAE
    train_mae = mae_check(train_label, train_pred)
    valid_mae = mae_check(valid_label, valid_pred)
    test_mae = mae_check(test_label, test_pred)

    # 각 세트에 대한 RMSE
    train_rmse = rmse_check(train_label, train_pred)
    valid_rmse = rmse_check(valid_label, valid_pred)
    test_rmse = rmse_check(test_label, test_pred)


    # 각 세트에 대한 R2
    train_r2 = r2_check(train_label, train_pred)
    valid_r2 = r2_check(valid_label, valid_pred)
    test_r2 = r2_check(test_label, test_pred)


    return {'train_label': train_label, 'train_pred': train_pred, 'train_id' : train_id,
            'valid_label': valid_label, 'valid_pred': valid_pred, 'valid_id' : valid_id,
            'test_label': test_label, 'test_pred': test_pred, 'test_id' : test_id}, {'train_mae': train_mae, "valid_mae": valid_mae, 'test_mae': test_mae,
            'train_rmse': train_rmse, 'valid_rmse': valid_rmse, 'test_rmse': test_rmse,
            'train_r2': train_r2, 'valid_r2': valid_r2, 'test_r2':test_r2}
