function [ x0_dqt, init_err ] = get_dual_quaternions_init_val( w3d, uv, As )
if size(w3d,1) < size(w3d,2)
    w3d = w3d'; % 转成N行
end
if size(uv,1) < size(uv,2)
    uv = uv';
end
assert(length(w3d(:,1)) == length(uv(:,1)))

w = [w3d(:,1:3), ones(length(w3d(:,1)), 1)];
uv = [uv(:,1:2), ones(length(uv(:,1)), 1)];
Pa = DLT(w, uv); % 利用DLT法求初值
Rt0 = As\Pa;
[ us , s , vs ] = svd(Rt0(1:3,1:3));
scale = 1/norm(s);
if det(us*vs')<0 % 保证det(R)==1，不能为负数
    Rt = [-us*vs', scale*Rt0(:,end)]; % 参考链接：https://blog.csdn.net/dfdfdsfdfdfdf/article/details/53213240
else
    Rt = [us*vs', scale*Rt0(:,end)];
end

reproj_err = GetReprojectError(As, Rt, uv, w);
init_err = sqrt((reproj_err'*reproj_err)/length(reproj_err));
x0_dqt = GetInitVal(Rt);

end

function [ RTs ] = GetRt(x0)
q0=x0(1); q1=x0(2); q2=x0(3); q3=x0(4); p0=x0(5); px=x0(6); py=x0(7); pz=x0(8);
RTs = [q0^2+q1^2-q2^2-q3^2    2*(q1*q2-q0*q3)      2*(q0*q2+q1*q3)      2*q0*px - 2*q1*p0 + 2*q2*pz - 2*q3*py
    2*(q0*q3+q1*q2)        q0^2-q1^2+q2^2-q3^2  2*(q2*q3-q0*q1)      2*q0*py - 2*q1*pz - 2*q2*p0 + 2*q3*px
    2*(q1*q3-q0*q2)        2*(q0*q1+q2*q3)      q0^2-q1^2-q2^2+q3^2  2*q0*pz + 2*q1*py - 2*q2*px - 2*q3*p0];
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

function [ init_val ] = GetInitVal(Rt)
R_t = Rt(1:3,1:3)';
a = R_t(:);
qz2 = (a(3) + a(7))*(a(6)+a(8))/(4*(a(2)+a(4)));
assert(qz2 >= 0)
q3 = sqrt(qz2);
q2 = (a(2) + a(4))/(a(3)+a(7))*q3;
q1 = (a(3) + a(7))/(a(6)+a(8))*q2;
q02 = a(1)-(q1^2-q2^2-q3^2);
assert(q02 >= 0)
q0 = sqrt(q02);

q0q3 = (a(4) - a(2))/4;
if q0q3*q0*q3 < 0
    q0 = -q0; % 将q0和q3的符号调整对
end
if abs(a(2) - 2*(q1*q2-q0*q3)) > 1e-5 % 符号调整对后仍然误差过大，则调整q3符号 %% 某些极端情况这里可能有bug，比如a(2)本身远小于1e-5。保险起见可以多校验几个位置
    q3 = -q3;
    q2 = -q2;
    q1 = -q1;
    if q0q3*q0*q3 < 0
        q0 = -q0;
    end
end

A = [-2*q1 2*q0 -2*q3 2*q2
    -2*q2 2*q3 2*q0 -2*q1
    -2*q3 -2*q2 2*q1 2*q0];
t = Rt(1:3, 4);
rs = A\t;
p0 = rs(1);
px = rs(2);
py = rs(3);
pz = rs(4);

RTs = GetRt( [q0 q1 q2 q3 p0 px py pz ] );
err = norm(RTs - Rt);
assert(err < 1e-7) % 校验计算没错
init_val = [ q0 q1 q2 q3 p0 px py pz ];
end

%% DLT部分

function [ P ] = DLT( XYZ,uv )
% 该函数根据已知的三维点和二维点计算线性化的摄像机矩阵
[uv,T] = normalize(uv);
[XYZ,U] = normalize(XYZ);
% 将三维坐标和二维坐标归一化

% uv = uv';
% XYZ = XYZ';
% 为什么要转置？因为要满足 uv2=T*uv

A1 = [  zeros(size(XYZ,1),4)
    XYZ];
A2 = [  -XYZ
    zeros(size(XYZ,1),4)];
A3 = [ uv(:,2).*XYZ(:,1),uv(:,2).*XYZ(:,2),uv(:,2).*XYZ(:,3),uv(:,2).*XYZ(:,4)
    -uv(:,1).*XYZ(:,1),-uv(:,1).*XYZ(:,2),-uv(:,1).*XYZ(:,3),-uv(:,1).*XYZ(:,4)];
A = [A1 A2 A3];

[~,~,P] = svd(A);
P = P(:,end);% 最后一列是解
P = [P(1:4)';P(5:8)';P(9:12)'];% 初始值
P = T\P*U;

end

function [ pos,T ] = normalize( pos )
% 归一化
% 使得坐标的中心在原点，到原点的平均距离为sqrt(2)
if(size(pos,2)==3)
    uv=pos;
    dis = 0;
    tx=-mean(uv(:,1));
    ty=-mean(uv(:,2));
    uv(:,1)=uv(:,1)+ones(size(uv,1),1)*tx;
    uv(:,2)=uv(:,2)+ones(size(uv,1),1)*ty;
    for i=1:size(uv,1)
        dis=dis+sqrt(uv(i,1:2)*uv(i,1:2)');
    end
    v=sqrt(2)/(dis/size(uv,1));
    tx=tx*v;
    ty=ty*v;
    T=[v  0  tx
        0  v  ty
        0  0  1];
    pos = T*pos';
    %     pos=T*[pos';ones(1,size(pos,1))];% 归一化
    pos = pos(1:3,:)';
elseif(size(pos,2)==4)
    dis = 0;
    XYZ=pos;
    tx=-mean(XYZ(:,1));
    ty=-mean(XYZ(:,2));
    tz=-mean(XYZ(:,3));
    XYZ(:,1)=XYZ(:,1)+ones(size(XYZ,1),1)*tx;
    XYZ(:,2)=XYZ(:,2)+ones(size(XYZ,1),1)*ty;
    XYZ(:,3)=XYZ(:,3)+ones(size(XYZ,1),1)*tz;% 把中心移到原点
    for i=1:size(XYZ,1)
        dis=dis+sqrt(XYZ(i,1:3)*XYZ(i,1:3)');
    end
    v=sqrt(2)/(dis/size(XYZ,1));
    tx=tx*v;
    ty=ty*v;
    tz=tz*v;
    
    T=[ v  0  0 tx
        0  v  0 ty
        0  0  v tz
        0  0  0 1 ];
    pos = T*pos';
    %     pos=T*[pos';ones(1,size(pos,1))];% 归一化
    pos = pos(:,:)';
end

end
