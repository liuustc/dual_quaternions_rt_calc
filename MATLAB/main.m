close all
clear all
format long g


path = 'D:\20200102\to_liuhui_20200330\dual_quaternions_rt_calc\dual_quaternions_rt_calc\cali_09\²ÎÊý';
As = load([path, '/As_k3r_new.txt']);
k3r_new = load([path, '/k3r_new.txt']);
w3d = load([path, '/w3d_bazi_mean.txt']);

data_path = 'D:\20200102\to_liuhui_20200330\dual_quaternions_rt_calc\dual_quaternions_rt_calc\cali_09\';
N = 78;

t1 = tic;
error_collect = zeros(N, 3);
for idx = 1:N 
    disp(['µÚ', num2str(idx), '·ùÍ¼'])
    tic
    uv = load([data_path, num2str(idx), '/uv_without_distortion.txt']);
    [~, ia, ib] = intersect(uv(:,end), w3d(:,end));
    
    w = [w3d(ib,1:3), ones(length(ib), 1)];
    uv = [uv(ia,1:2), ones(length(ia), 1)];
    
    [ x0_dqt, ~ ] = get_dual_quaternions_init_val( w, uv, As );
    [ optimized_dual_quaternions, Rt_optimized, optimized_reproject_error, c_err ] = optimize_dual_quaternions( x0_dqt, As, uv, w );
    tm = toc;
    fprintf('reproject mean error %.3fpix, constrain error [ %e, %e ], runtime %.3fs\n\n', optimized_reproject_error, c_err(1), c_err(2), tm)
    
    error_collect(idx, :) = [idx, optimized_reproject_error, tm];
end
index = error_collect(:,1);
error_pix = error_collect(:,2);
runtime_s = error_collect(:,3);
t = table(index, error_pix, runtime_s)
dt = toc(t1);
fprintf('runtime: %.4fs\n', dt);