%preamble
% Parameters
L_x = 1000;     % domain length in x
L_z = 800;     % domain length in z
x_0 = L_x/4;   % Gaussian center x
z_0 = 150;     % Gaussian center z
Amp = 5;       % forcing amplitude
U0 = 0.8;       % background velocity
sig_x = 50;    % Gaussian width x
sig_z = 40;    % Gaussian width z
N_x = 128;     % number of x points (FFT-friendly)
N_z = 100;     % number of z intervals
delta_x = L_x / N_x;
delta_z = L_z / N_z;


% Grids
x = linspace(0,L_x,N_x);      % x-grid
z = linspace(0,L_z,N_z+1);    % z-grid

[X,Z] = meshgrid(x,z); % Gridpoints

function dwdz = richardson_dz(w,delta_z,N_x,N_z)
%using Richardson extrapolation to compute dw/dz
    dwdz = zeros(N_z+1,N_x);
    k = 3:N_z-1;
    %centred differences
    d1 = (w(k+1,:)-w(k-1,:))./(2*delta_z);
    d2 = (w(k+2,:)-w(k-2,:))./(4*delta_z);
    %Richardson extrapolation
    dwdz(k,:) = (4*d1-d2)/3;
    %endpoints
    dwdz(2,:) = (w(3,:)-w(1,:))/(2*delta_z);
    dwdz(end-1,:) = (w(end,:)-w(end-2,:))/(2*delta_z);%centred differences
    dwdz(1,:) = (w(2,:)-w(1,:))/delta_z; %forward difference
    dwdz(end,:) = zeros(1,N_x); %initial condition
end

f = -Amp .* exp(-(X-x_0).^2/(2*sig_x^2)) .* exp(-(Z-z_0).^2/(2*sig_z^2));
eps = 1e-10;
maxit = 50;

U0_vals = linspace(0,30,31);
P_vals_real = zeros(1,31);

u_hub_vals = zeros(1,2);
u_hub=1;
u_hub_new = 0;
U0 = 10;
iterations = 0;
while abs(u_hub_new-u_hub)>eps && iterations<maxit
    iterations = iterations + 1;
    u_hub = u_hub_new; 
    f_real = f.*(U0-u_hub).^2;
    
    % FFT along x (columns) of force
    f_real_hat = fft(f_real,[],2);   % FFT along x, size (N_z+1 x N_x)
    
    % Solve ODE along z for each Fourier mode
    w_real_hat = zeros(size(f_real_hat));  % preallocate space
    
    delta_z = L_z / N_z;        % grid spacing in z
    N = N_z;
    
    % Finite difference matrix for z-derivatives
    a = @(k) U0 * (-2/delta_z^2 - (k)^2); 
    b = U0 / delta_z^2;
    main_diag = zeros(N,1);
    off_diag  = b * ones(N,1);
    
    for j = 1:N_x
        if j == 1
            w_real_hat(:,j) = 0;
            continue
        end

        k = 2*pi*(j-1)/L_x;  % Fourier Mode
        main_diag(:) = a(k);
        A = spdiags([off_diag main_diag off_diag], -1:1, N, N);
        A(N,N-1) = 2*b; % Neuman conditions
        
        % Compute df/dz using centered differences
        f_real_col = f_real_hat(:,j);   % size N+1
        F_real_k = zeros(N,1);
        F_real_k(2:N-1) = -(f_real_col(3:N) - f_real_col(1:N-2)) / (2*delta_z);
        F_real_k(1) = -(f_real_col(2)-f_real_col(1))/delta_z;
        F_real_k(N) = -(f_real_col(N+1)-f_real_col(N))/delta_z;
        
        % Solve system
        w_real_k = A \ F_real_k;
        w_real_hat(:,j) = [0; w_real_k];  % include w(0)=0
    end
    
    % Convert back to x space
    w_real = ifft(w_real_hat,[],2,'symmetric');  % w(x,z), size (N_z+1 x N_x)
    
    % Compute dw/dz
    dwdz_real = richardson_dz(w_real, delta_z, N_x, N_z);
    
    % Integrate along x to get u
    %x = linspace(0, L_x, N_x);
    u_real = cumtrapz(x, -dwdz_real, 2); % integrate -dw/dz along x
    u_real = u_real - mean(u_real,2);
    
    u_hub_new = interp2(X, Z, u_real, x_0, z_0, 'linear');
    u_hub_vals(iterations) = u_hub_new;
end

u_hub_vals0 = [0 u_hub_vals];

diff = abs(u_hub_vals0(1:end-1)-u_hub_vals);
lambda = diff(2:end)./diff(1:end-1);
plot(0:6, u_hub_vals0,'-oc','LineWidth',2)
hold on
plot(1:5,lambda,'-*g','LineWidth',2)
grid on
legend('$u^{(n)}(x_0,z_0)$','$\left|\frac{u^{(n+1)}(x_0,z_0)-u^{(n)}(x_0,z_0)}{u^{(n)}(x_0,z_0)-u^{(n-1)}(x_0,z_0)}\right|$','interpreter','latex','FontSize',14)
title('Convergence of $u(x_0,z_0)$','FontSize',16,'Interpreter','latex')
xlabel('$n$','Interpreter','latex','FontSize',15)
ylim([-0.05 0.1])
