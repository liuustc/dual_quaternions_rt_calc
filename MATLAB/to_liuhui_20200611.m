%% OK
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [ x_element ] = liwm_2020_cal_rt_dualquater_LM(w3d, pix, As,max_ite,x0_dqt,flag_disp)

%  x0_element = [ 1 0 0 0 0 0 0 0]  ;
% options=optimset('LargeScale','off','Display','iter','TolFun',1e-30,'TolX',1e-35,'Algorithm','Levenberg-Marquardt','MaxFunEvals',1e+100,'MaxIter',1000000);
if 1 == flag_disp
    options=optimset('LargeScale','off','Display','iter','TolFun',1e-30,'TolX',1e-35,'Algorithm','Levenberg-Marquardt','MaxFunEvals',1e+100,'MaxIter',1000000);
end
if 0 == flag_disp
    options=optimset('LargeScale','off','Display','off','TolFun',1e-30,'TolX',1e-35,'Algorithm','Levenberg-Marquardt','MaxFunEvals',1e+100,'MaxIter',1000000);
end
[x_element ,fval] =lsqnonlin(@fun_single_dualquater_2020,x0_dqt,[],[],options,pix,w3d,As);
% [R]=element_R(x2); R=R./norm(R);R(:,4)=x2(5:7);

end
function [F5]=fun_single_dualquater_2020(x0,U,W_matrix,A)
F5=[];
[m,n]=size(U);
u=U(1,:);v=U(2,:);x1=W_matrix(1,:);y1=W_matrix(2,:);z1=W_matrix(3,:);
if 0
    a0=x0(1); a1=x0(2); a2=x0(3); a3=x0(4); a4=x0(5); a5=x0(6); a6=x0(7);
    RTs=[a0^2+a1^2-a2^2-a3^2 2*(a1*a2-a0*a3) 2*(a1*a3+a0*a2) a4
        2*(a1*a2+a0*a3) a0^2-a1^2+a2^2-a3^2 2*(a2*a3-a0*a1) a5
        2*(a1*a3-a0*a2) 2*(a2*a3+a0*a1) a0^2-a1^2-a2^2+a3^2 a6];
end
q0=x0(1); q1=x0(2); q2=x0(3); q3=x0(4); p0=x0(5); px=x0(6); py=x0(7); pz=x0(8);
RTs = [q0^2+q1^2-q2^2-q3^2    2*(q1*q2-q0*q3)      2*(q0*q2+q1*q3)      2*q0*px - 2*q1*p0 + 2*q2*pz - 2*q3*py
    2*(q0*q3+q1*q2)        q0^2-q1^2+q2^2-q3^2  2*(q2*q3-q0*q1)      2*q0*py - 2*q1*pz - 2*q2*p0 + 2*q3*px
    2*(q1*q3-q0*q2)        2*(q0*q1+q2*q3)      q0^2-q1^2-q2^2+q3^2  2*q0*pz + 2*q1*py - 2*q2*px - 2*q3*p0];

RTs(1:3,1:3)=RTs(1:3,1:3)./norm(RTs(1:3,1:3));
for i=1:n
    F=A*RTs(1:3,:)*[x1(i);y1(i);z1(i);1];
    ur=u(i)-F(1)/F(3);
    vr=v(i)-F(2)/F(3);
    F5=[F5;ur;vr];
    clear ur vr F
end
F5 = [ F5 ; q0^2+q1^2+q2^2+q3^2-1 ];
F5 = [ F5 ;  q0*p0 + q1*px + q2*py + q3*pz  ];

end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
