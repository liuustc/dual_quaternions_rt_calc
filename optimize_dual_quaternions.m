function [ optimized_dual_quaternions, Rt_optimized, optimized_reproject_error, constrain_err ] = optimize_dual_quaternions( x0_init, As, uv, w )
options = optimset('LargeScale','off','Display','off','TolFun',1e-30,'TolX',1e-35,'Algorithm','Levenberg-Marquardt','MaxFunEvals',1e+100,'MaxIter',1000000);
[optimized_dual_quaternions ,~] =lsqnonlin(@CostFun, x0_init, [], [], options, As, uv, w);

Rt_optimized = GetRt(optimized_dual_quaternions);
reproj_err_optimized = GetReprojectError(As, Rt_optimized, uv, w);

uerr = reproj_err_optimized(1:length(reproj_err_optimized)/2);
verr = reproj_err_optimized(length(reproj_err_optimized)/2+1:end);
error_mean = mean(sqrt(uerr.*uerr+verr.*verr));
constrain_err = ConstrainError(optimized_dual_quaternions);
% disp(sprintf('reproject mean error %.3fpix, constrain error [ %e, %e ], runtime %.3fs\n', error_mean, c_err(1), c_err(2), tm))
optimized_reproject_error = error_mean;
end

%%
function [ RTs ] = GetRt(x0)
q0=x0(1); q1=x0(2); q2=x0(3); q3=x0(4); p0=x0(5); px=x0(6); py=x0(7); pz=x0(8);
RTs = [q0^2+q1^2-q2^2-q3^2    2*(q1*q2-q0*q3)      2*(q0*q2+q1*q3)      2*q0*px - 2*q1*p0 + 2*q2*pz - 2*q3*py
    2*(q0*q3+q1*q2)        q0^2-q1^2+q2^2-q3^2  2*(q2*q3-q0*q1)      2*q0*py - 2*q1*pz - 2*q2*p0 + 2*q3*px
    2*(q1*q3-q0*q2)        2*(q0*q1+q2*q3)      q0^2-q1^2-q2^2+q3^2  2*q0*pz + 2*q1*py - 2*q2*px - 2*q3*p0];
end

function [c_err] = ConstrainError(x0)
q0=x0(1); q1=x0(2); q2=x0(3); q3=x0(4); p0=x0(5); px=x0(6); py=x0(7); pz=x0(8);
c1 = q0^2+q1^2+q2^2+q3^2-1;
c2 = q0*p0 + q1*px + q2*py + q3*pz;
c_err = [c1; c2];
end

function [ err ] = GetReprojectError(As, Rt, uv, w3d)
if size(w3d,1) > size(w3d,2)
    w3d = w3d';
end
if size(uv,1) > size(uv,2)
    uv = uv';
end
assert(length(w3d(1,:)) == length(uv(1,:)))
uv = [uv(1:2,:); ones(1,length(uv(1,:)))];
w3d = [w3d(1:3,:); ones(1,length(w3d(1,:)))];

reproj = As*Rt(1:3,1:4)*w3d;
reproj(1,:) = reproj(1,:)./reproj(3,:);
reproj(2,:) = reproj(2,:)./reproj(3,:);
err = uv(1:2, :) - reproj(1:2,:);
uv_err = [err(1,:)'; err(2,:)'];
err = uv_err;

end

function [err] = CostFun(x0, As, uv, w)
Rt = GetRt(x0);
reproj_err = GetReprojectError(As, Rt, uv, w);
c = ConstrainError(x0);
c1 = ones(size(reproj_err))*c(1);
c2 = ones(size(reproj_err))*c(2); % 每个方程都应该带约束，而不是全部方程只带一个约束。这样不仅更合理，对运算速度的提升也非常巨大
err = [ reproj_err ;  c1; c2 ];
end

